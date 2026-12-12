"""Scalar independent envelope/calibration audit, no private predictive inputs."""
import argparse,math
import numpy as np
from run_round2_headroom import OUT,DEV,REPO,read,write,sha,verify

def scalar(x,r):
    lower=max(.003,.1*math.exp(-r));upper=min(3.,.1*math.exp(r));q,v,S,W,P=x[1:6];c=x[8]
    k=math.sqrt(P)*max(W-S,0);L=min(q*max(W-S,0),q*max(308.15-S,0));points=[lower,upper]
    for valve in (v,c):
        if k*valve>0 and lower<L/(k*valve)<upper:points.append(L/(k*valve))
    vals=[(min(a*k*c,L)-min(a*k*v,L))/10 for a in points];mn,mx=min(vals),max(vals)
    flat=min(map(abs,vals))<=1e-12 or mn<=0<=mx;active=max(map(abs,vals))>1e-12
    head=[(L-min(a*k*v,L))/10 for a in (lower,upper)]
    return dict(alpha_interval=[lower,upper],remaining_proxy_interval=[min(head),max(head)],contrast_interval=[mn,mx],possible_flat=bool(flat),possible_active=bool(active),decision=-1 if flat and active else 1 if active else 0)

def check_output(x,r,got):
    out=scalar(x,r)
    for k in ('alpha_interval','remaining_proxy_interval','contrast_interval'):np.testing.assert_allclose(out[k],got[k],rtol=0,atol=2e-15)
    for k in ('possible_flat','possible_active','decision'):assert out[k]==got[k]
    return out

def development():
    m=read(DEV/'model.json');lock=read(DEV/'model_lock.json');p=read(DEV/'development_protocol.json');r=read(DEV/'development_review.json')
    assert lock['model_sha256']==sha(DEV/'model.json') and lock['development_review_sha256']==sha(DEV/'development_review.json') and lock['protocol_sha256']==sha(DEV/'development_protocol.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    data=[]
    for n,h in p['inputs'].items():
        assert sha(REPO/n)==h;a=np.load(REPO/n);ids=np.array([f'{c}@{i}@{b}' for c,i,b in zip(a['case'],a['origin'],a['arm'])])
        for key in sorted(set(ids)):
            ix=np.flatnonzero(ids==key);j=ix[0];data.append((key,a['x'][j],max(abs(a['y'][ix]))>1e-4,str(a['building'][j])))
    radius_max=max(abs(math.log(.003/.1)),abs(math.log(3/.1)));scores={}
    for key,x,y,b in data:
        truthkey='possible_active' if y else 'possible_flat'
        if scalar(x,0)[truthkey]:s=0.
        elif not scalar(x,radius_max)[truthkey]:s=None
        else:
            lo,hi=0.,radius_max
            for _ in range(60):
                mid=(lo+hi)/2
                if scalar(x,mid)[truthkey]:hi=mid
                else:lo=mid
            s=hi
        scores[key]=s
    grouped={b:max([scores[k] for k,x,y,g in data if g==b and scores[k] is not None],default=0.) for b in m['training_buildings']}
    for b,s in grouped.items():assert abs(s-m['building_max_scores'][b])<2e-12
    radius=max(grouped.values());radius=min(radius_max,radius+1e-10) if radius else radius
    assert abs(radius-m['radius'])<2e-12 and m['unsupported']==sum(v is None for v in scores.values())
    for b,fold in r['lobo'].items():
        value=max(v for g,v in grouped.items() if g!=b);value=min(radius_max,value+1e-10) if value else value
        assert abs(value-fold['model']['radius'])<2e-12
        for k,x,y,g in data:
            if g==b:check_output(x,value,r['lobo_predictions'][k])
    write(DEV/'independent_audit.json',dict(status='complete_verified',model_sha256=sha(DEV/'model.json'),model_lock_sha256=sha(DEV/'model_lock.json'),source_sha256=sha(__file__),doses=len(data),buildings=len(grouped),checks='Independent scalar calibration radii, all12building-excluded predictions, no private fields. Empirical interval not coverage guarantee.'))
    print('HEADROOM_DEVELOPMENT_AUDIT',len(data),len(grouped))

def fresh():
    verify();r=read(OUT/'verified_review.json');m=read(OUT/'model.json')
    for n,h in r['inputs'].items():assert sha(OUT/(n+'.json'))==h
    for n,h in r['receipts'].items():assert sha(OUT/n)==h
    if r['status']=='complete_verified_insufficient':
        write(OUT/'independent_audit.json',dict(status='complete_verified_insufficient',review_sha256=sha(OUT/'verified_review.json')));return
    assert sha(OUT/'public_labels.npz')==r['public_labels_sha256'];a=np.load(OUT/'public_labels.npz');rowids=np.array([f'{c}@{i}@{b}' for c,i,b in zip(a['case'],a['origin'],a['arm'])]);keys=a['dose_ids'];first=a['dose_first'];outs=[]
    for j,k in enumerate(keys):
        case,i,name=str(k).split('@');d=read(OUT/(case+'.json'));s=next(s for s in d['states'] if s['index']==int(i));b=next(b for b in s['branches'] if b['name']==name);ref=s['branches'][0]
        y=[b['public_received_temperature_K'][h][s['target']]-ref['public_received_temperature_K'][h][s['target']] for h in range(1,7)]
        np.testing.assert_array_equal(y,a['y'][rowids==k]);assert bool(max(map(abs,y))>1e-4)==bool(a['active_label'][j])
        receipt=read(OUT/(case+f'@{i}.receipt.json'));arm=next(v for v in receipt['arms'] if v['name']==name)
        x=a['x'][first[j]];np.testing.assert_array_equal(x,arm['public_x'][0]);out=check_output(x,m['radius'],r['outputs'][j]);check_output(x,m['radius'],arm['public_headroom']);outs.append(out)
    fields={n:a[n][first] for n in ('building','window','climate')};fields['direction']=np.where(a['x'][first,8]>a['x'][first,2],'increase','decrease');fields['state']=np.array([f'{c}@{i}' for c,i in zip(a['case'][first],a['origin'][first])]);truth=a['active_label']
    for group,metric in r['metrics'].items():
        mask=np.ones(len(keys),bool) if group=='overall' else fields[group.split(':')[0]]==group.split(':')[1];ii=np.flatnonzero(mask);n=len(ii);dec=[j for j in ii if outs[j]['decision']!=-1]
        assert metric['doses']==n and metric['abstentions']==n-len(dec)
        covered=sum(outs[j]['possible_active' if truth[j] else 'possible_flat'] for j in ii)
        assert metric['label_set_coverage']==covered/n and metric['decisive_coverage']==len(dec)/n
        assert metric['selective_accuracy']==(None if not dec else sum(outs[j]['decision']==truth[j] for j in dec)/len(dec))
        for active,key in ((True,'active_decisive_recall'),(False,'flat_decisive_recall')):
            jj=[j for j in ii if bool(truth[j])==active];assert metric[key]==(None if not jj else sum(outs[j]['decision']==int(active) for j in jj)/len(jj))
    o=r['metrics']['overall'];okay=lambda value,threshold:value is not None and value>=threshold
    active_states=set(fields['state'][truth]);active_buildings=set(fields['building'][truth])
    gates=dict(set_coverage=okay(o['label_set_coverage'],.95),decisive_coverage=okay(o['decisive_coverage'],.6),selective_accuracy=okay(o['selective_accuracy'],.95),active_decisive_recall=okay(o['active_decisive_recall'],.7),flat_decisive_recall=okay(o['flat_decisive_recall'],.7),support=len(active_states)>=3 and len(active_buildings)>=2 and o['flat']>=10 and len(set(fields['building']))==3 and set(fields['window'])=={'arrival','unoccupied'})
    for g,m in r['metrics'].items():
        if g.startswith(('building:','window:')) or g=='climate:phoenix':gates[g+':set_coverage']=okay(m['label_set_coverage'],.95);gates[g+':decisive_coverage']=okay(m['decisive_coverage'],.4)
    assert gates==r['gates'] and r['passed']==all(gates.values())
    write(OUT/'independent_audit.json',dict(status='complete_verified',review_sha256=sha(OUT/'verified_review.json'),model_sha256=sha(OUT/'model.json'),source_sha256=sha(__file__),doses=len(keys),checks='Independent scalar interval extrema/decisions, public labels/receipts and allgroupmetrics; fullnative/sham/RNG/valvedelivery isolation separately audited. No private predictor inputs.'))
    print('HEADROOM_FRESH_AUDIT',len(keys),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--development',action='store_true');a=p.parse_args();development() if a.development else fresh()

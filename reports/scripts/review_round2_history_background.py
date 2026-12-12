"""Reconstruct all delayed history/event updates, forecasts and fixed gates."""
import json
import numpy as np
from run_round2_history_background import OUT,OLD,CASES,NAMES,plan,sha,write,REPO
from review_round2_horizon_residual import expected_tags,metric

PRIMARY='history_mode'
SHARED=REPO/'experiments/round2/analysis/schedule_forcing'
ACTIVE=REPO/'experiments/round2/analysis/hybrid_forecast/active_branches'


def reconstruct(d,a,old):
    n=a['features'].shape[1];w=np.zeros((7,n,4));cov=np.tile(np.eye(4)/10.,(7,n,1,1));count=np.zeros(7,dtype=int)
    mw=np.zeros((2,7,7,n));mc=np.full_like(mw,10.);mn=np.zeros((2,7,7),dtype=int)
    tags=expected_tags(old['age_mode']);bg={};ev={};cache={};checkpoint=None
    for j,index in enumerate(a['label_index']):bg.setdefault(int(index),[]).append(j)
    for r in d['event_labels']:ev.setdefault(r['label_index'],[]).append(r)
    if a['label_index'].max()>881 or max(ev)>881:raise ValueError('Future training label')
    for index in range(1,882):
        for j in bg.get(index,[]):
            origin=int(a['label_origin'][j]);h=int(a['label_h'][j])-1;x=a['label_x'][j];y=a['label_y'][j]
            if index-origin!=h+1 or tuple(tags[origin-1])!=(-1,-1) or not np.array_equal(x,a['features'][origin-1]):raise ValueError('Invalid stable label origin')
            if not np.all(old['age_mode'][origin-1:index]==old['age_mode'][origin-1]):raise ValueError('Stable label crossed mode')
            px=np.einsum('nij,nj->ni',cov[h],x);k=px/(.999+np.einsum('ni,ni->n',x,px))[:,None]
            w[h]+=k*(y-np.einsum('ni,ni->n',w[h],x))[:,None]
            c=(cov[h]-np.einsum('ni,nj->nij',k,px))/.999;cov[h]=(c+c.transpose(0,2,1))/2;count[h]+=1
        for r in ev.get(index,[]):
            origin=r['origin'];h=r['horizon']-1;tag=(r['direction'],r['age']);target=np.asarray(r['residual'])
            if index-origin!=h+1 or tuple(tags[origin-1])!=tag:raise ValueError('Invalid event label clock')
            if not np.all(old['age_mode'][origin-1:index]==old['age_mode'][origin-1]):raise ValueError('Event crossed mode')
            if not np.array_equal(cache[origin][h],r['background']):raise ValueError('Origin history correction not frozen')
            if not np.array_equal(np.asarray(r['baseline_residual'])-r['background'],target):raise ValueError('Event residual not separated')
            z=tag+(h,);c=mc[z];k=c/(.999+c);mw[z]+=k*(target-mw[z]);mc[z]=(c-k*c)/.999;mn[z]+=1
        history=np.einsum('hni,ni->hn',w,a['features'][index-1]);history=np.where((count>=48)[:,None],history,0.);cache[index]=history.copy()
        event=0 if tags[index-1,0]<0 else mw[tuple(tags[index-1])+(0,)]
        baseline=a['predictions'][index-1,0]
        if not np.array_equal(baseline+history[0],a['predictions'][index-1,2]) or not np.allclose(baseline+history[0]+event,a['predictions'][index-1,3],atol=3e-12,rtol=0):raise ValueError('Point forecast reconstruction differs')
        if index==865:
            checkpoint=dict(weights=w.copy(),cov=cov.copy(),counts=count.copy(),mode_weights=mw.copy(),mode_cov=mc.copy(),mode_counts=mn.copy())
    final=dict(weights=w,cov=cov,counts=count,mode_weights=mw,mode_cov=mc,mode_counts=mn)
    for name,value in final.items():
        if not np.array_equal(value,a[name]) or not np.array_equal(checkpoint[name],a['checkpoint_'+name]):raise ValueError('Final/checkpoint RLS differs '+name)
    return cache[865],checkpoint['mode_weights'][0,0],dict(background_labels=len(a['label_h']),event_labels=len(d['event_labels']),
        checkpoint_background_counts=checkpoint['counts'].tolist(),checkpoint_event_min=int(checkpoint['mode_counts'].min()),checkpoint_event_max=int(checkpoint['mode_counts'].max()))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked sources differ')
    previous=json.loads((OLD/'verified_review.json').read_text());cases=[];inputs={}
    pools={s:{} for s in ('overall','occupied','arrival','checkpoint','endpoint','effect','colder_SAT','higher_pressure')};profiles={h:[] for h in range(7)}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text());prior=next(c for c in previous['cases'] if c['case']==key)
        if d['status']!='complete_exact_replay' or not d['all_old_outputs_exact'] or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Unverified replay')
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')));scores={}
        parent=json.loads((OLD/(key+'.json')).read_text());active=json.loads((ACTIVE/(key+'.json')).read_text())
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a,np.load(SHARED/(key+'.npz'),allow_pickle=False) as shared,np.load(OLD/(key+'.npz'),allow_pickle=False) as old:
            pred=a['predictions'];ix=a['index'];target=shared['targets']
            if pred.shape!=(881,4,target.shape[1]) or not np.isfinite(pred).all() or not np.array_equal(ix,np.arange(1,882)):raise ValueError('Incomplete forecast coverage')
            if not np.array_equal(pred[:,0],old['predictions'][:,0]) or not np.array_equal(pred[:,1],old['predictions'][:,2]):raise ValueError('Old arm changed')
            history,event,learning=reconstruct(d,a,shared)
            masks=dict(overall=ix>=288,occupied=(ix>=288)&shared['occupied'],arrival=(ix>=864)&(ix<=871),checkpoint=ix==865)
            for scope,mask in masks.items():
                scores[scope]={}
                for j,name in enumerate(NAMES):
                    error=(pred[mask,j]-target[mask]).reshape(-1);scores[scope][name]=metric(error);pools[scope].setdefault(name,[]).append(error)
            profiles[0].append(pred[864,3]-target[864])
        rows={s:{name:[] for name in NAMES} for s in ('endpoint','effect','colder_SAT','higher_pressure')}
        reference=np.asarray(d['paths'][0]);physical_ref=np.asarray(active['trials'][0]['actual'])
        for j,trial in enumerate(active['trials']):
            actual=np.asarray(trial['actual']);paths=np.asarray(d['paths'][j]);oldpaths=np.asarray(parent['paths'][j])
            if paths.shape!=(4,6,actual.shape[1]) or not np.isfinite(paths).all() or not np.array_equal(paths[0],oldpaths[0]) or not np.array_equal(paths[1],oldpaths[2]):raise ValueError('Old branch changed')
            if not np.allclose(paths[2],paths[0]+history[1:],atol=3e-12,rtol=0) or not np.allclose(paths[3],paths[2]+event[1:],atol=3e-12,rtol=0):raise ValueError('Branch history/mode separation differs')
            for z,name in enumerate(NAMES):
                rows['endpoint'][name].append(paths[z,-1]-actual[-1])
                if j:
                    response=paths[z]-reference[z]
                    if not np.allclose(response,oldpaths[0]-np.asarray(parent['paths'][0])[0],atol=3e-12,rtol=0):raise ValueError('Action response changed')
                    error=response[-1]-(actual[-1]-physical_ref[-1]);rows['effect'][name].append(error);rows[trial['name']][name].append(error)
            if j==0:
                for h in range(1,7):profiles[h].append(paths[3,h-1]-actual[h-1])
        for scope,names in rows.items():
            scores[scope]={}
            for name,values in names.items():
                e=np.concatenate(values);scores[scope][name]=metric(e);pools[scope].setdefault(name,[]).append(e)
        cases.append(dict(case=key,scores=scores,learning=learning,
            prior_best={s:min(v['mae_K'] for v in prior['scores'][s].values()) for s in prior['scores']}))
    metrics={s:{n:metric(np.concatenate(v)) for n,v in names.items()} for s,names in pools.items()}
    best={s:min(v['mae_K'] for v in values.values()) for s,values in previous['metrics'].items()}
    gates={s:metrics[s][PRIMARY]['mae_K']<=.95*best[s] for s in ('overall','occupied','arrival')}
    gates.update(per_case_overall=all(c['scores']['overall'][PRIMARY]['mae_K']<=1.01*c['prior_best']['overall'] for c in cases),
        per_case_arrival=all(c['scores']['arrival'][PRIMARY]['mae_K']<=1.05*c['prior_best']['arrival'] for c in cases),
        checkpoint_legacy=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=.75*min(v['mae_K'] for n,v in previous['cases'][i]['scores']['checkpoint'].items() if n in ('persistence','linear','anchor','readout_only')) for i,c in enumerate(cases)),
        checkpoint_latest=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=1.05*c['prior_best']['checkpoint'] for c in cases),
        endpoint=metrics['endpoint'][PRIMARY]['mae_K']<=.95*best['endpoint'],
        per_case_endpoint=all(c['scores']['endpoint'][PRIMARY]['mae_K']<=1.05*c['prior_best']['endpoint'] for c in cases))
    for s in ('effect','colder_SAT','higher_pressure'):gates['retain_'+s]=metrics[s][PRIMARY]['mae_K']<=1.01*previous['metrics'][s]['anchor']['mae_K']+1e-12
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=metrics,cases=cases,prior_best=best,gates=gates,primary=PRIMARY,forecast_qualified=all(gates.values()),
        reference_horizon=[dict(minutes=h*5,metrics=metric(np.concatenate(v))) for h,v in profiles.items()],
        scope='Predeclared four-arm public-only prequential forecast screen on four reused prefixes/two buildings. No physical thermal-state inputs, no independent validation or closed-loop comfort/Kaggle gain. Failed gates retained, no arm substitution.')
    write(OUT/'verified_review.json',result);print(json.dumps(dict(metrics=metrics,gates=gates,learning=[c['learning'] for c in cases]),indent=2))


if __name__=='__main__':main()

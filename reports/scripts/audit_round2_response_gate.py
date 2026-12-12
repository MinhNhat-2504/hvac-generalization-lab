"""Independent training-only optimality, test integrity and metric audit."""
import csv
import json
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_response_gate import OUT,TRAIN,OLD,ROOT,REPO,verify_plan,sha,write

def phi(x):
    ref=x[:,2];v=x[:,8];q=x[:,1]
    return np.column_stack([x[:,0],q,ref,x[:,3],x[:,4],x[:,5],x[:,6],x[:,7],v,x[:,10],x[:,11],v-ref,abs(v-ref),np.minimum(ref,v),np.maximum(ref,v),q*np.maximum(x[:,4]-x[:,3],0),q*ref,q*v])

def main():
    plan=verify_plan();r=json.loads((OUT/'verified_review.json').read_text());models=json.loads((OUT/'models.json').read_text())['models']
    assert r['status']=='complete_verified' and r['source_sha256']==sha(REPO/'reports/scripts/review_round2_response_gate.py') and r['predictions_sha256']==sha(OUT/'test_predictions.npz')
    with np.load(TRAIN/'public_local_predictions.npz',allow_pickle=False) as f:train={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(train['case'],train['origin'],train['arm'])]);worst_gradient=0.;worst_kkt=0.
    for building,model in models.items():
        mask=train['building']!=building;keys=sorted(set(ids[mask]));first=np.array([np.flatnonzero((ids==key)&mask)[0] for key in keys]);label=np.array([max(abs(train['y'][ids==key]))>1e-4 for key in keys]);z=phi(train['x'][first]);c=model['classifier']
        np.testing.assert_allclose(c['mean'],z.mean(0),atol=1e-12,rtol=1e-12);np.testing.assert_allclose(c['scale'],np.maximum(z.std(0),1e-8),atol=1e-12,rtol=1e-12)
        assert model['active_training_doses']==int(label.sum()) and model['training_doses']==len(keys)
        if c['constant'] is None:
            zz=np.column_stack([np.ones(len(z)),(z-np.asarray(c['mean']))/np.asarray(c['scale'])]);w=np.array(c['weights']);counts=np.bincount(label.astype(int),minlength=2);balanced=len(label)/(2*counts[label.astype(int)])
            gradient=zz.T@(balanced*(expit(zz@w)-label))/len(label);gradient[1:]+=w[1:];g=float(max(abs(gradient)));worst_gradient=max(worst_gradient,g);assert g<1e-5
        else:assert len(set(label))==1 and c['constant']==float(label[0])
        amp=model['amplitude'];active=mask&np.isin(ids,np.array(keys)[label]);assert (amp is None)==(not np.any(active))
        if amp is not None:
            x=train['x'];basis=np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50*(np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in amp['knots']])
            for j,h in enumerate((5,10,15,20,25,30)):
                m=active&(x[:,9]==h);scale=np.maximum(np.sqrt(np.mean(basis[m]**2,axis=0)),1e-8);np.testing.assert_allclose(scale,amp['scales'][j],atol=1e-12,rtol=1e-12)
                z=basis[m]/scale;w=np.array(amp['weights'][j]);grad=z.T@(z@w-train['y'][m])+.001*w
                kkt=max(float(np.max(np.maximum(-grad,0))),float(np.max(abs(grad[w>1e-8]))) if np.any(w>1e-8) else 0.);worst_kkt=max(worst_kkt,kkt);assert kkt<1e-7
    with np.load(OUT/'test_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    isolated=0;audited_branches=0
    for case,digest in r['inputs'].items():
        assert sha(OUT/(case+'.json'))==digest;d=json.loads((OUT/(case+'.json')).read_text());old=json.loads((TRAIN/(case+'.json')).read_text())
        assert d['public_prefix'][:882]==old['public_prefix'] and d['public_metadata']==old['public_metadata']
        with (ROOT/'results/training'/(case+'__V12.csv')).open() as f:rows=[[float(row[n]) for n in ('epoch','reward','comfort','energy','carbon','occupancy')] for row in csv.DictReader(f)]
        for state in d['states']:
            assert state['index']>=1008;ref=state['branches'][0];assert ref['rows'][0]==rows[state['index']]
            for b in state['branches']:
                audited_branches+=1
                public=np.array(b['public_received_temperature_K']);physical=np.array(b['private_physical_temperature_K']);assert np.isfinite(public).all() and np.isfinite(physical).all()
                np.testing.assert_array_equal(public[0],np.array(ref['public_received_temperature_K'])[0])
                for i,row in enumerate(b['rows']):assert row[0]==ref['rows'][0][0]+300*i
                t=b['private_telemetry'][0];rt=ref['private_telemetry'][0];assert t.keys()==rt.keys()
                isolated+=all(abs(t[v]['flow_m3s']-rt[v]['flow_m3s'])<=1e-12 and abs(t[v]['sat_K']-rt[v]['sat_K'])<=1e-10 for v in t) and abs(t[state['vav']]['entering_water_K']-rt[state['vav']]['entering_water_K'])<=1e-10
    x=a['x'];p=np.zeros(len(x));ungated=np.zeros(len(x))
    for building,model in models.items():
        mask=a['building']==building;c=model['classifier'];zz=phi(x[mask]);p[mask]=c['constant'] if c['constant'] is not None else expit(np.column_stack([np.ones(mask.sum()),(zz-np.array(c['mean']))/np.array(c['scale'])])@np.array(c['weights']))
        amp=model['amplitude']
        if amp is not None:
            basis=np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50*(np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in amp['knots']])
            for j,h in enumerate((5,10,15,20,25,30)):
                m=mask&(x[:,9]==h);ungated[m]=(basis[m]/np.array(amp['scales'][j]))@np.array(amp['weights'][j])
    np.testing.assert_allclose(p,a['probability'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(ungated,a['prediction_ungated'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(np.where(p>=.5,ungated,0),a['prediction_gated'],atol=1e-12,rtol=1e-12)
    # Unique delivered commands are checked independently, and public targets
    # are reconstructed from branch observations, without physical labels.
    expected_count=0
    for case in r['inputs']:
        d=json.loads((OUT/(case+'.json')).read_text())
        for s in d['states']:
            seen=set();ref=s['branches'][0]
            for b in s['branches']:
                command=tuple((k,tuple(v)) for k,v in sorted(b['action'].items()))
                if command in seen:continue
                seen.add(command)
                if abs(b['delta_fraction'])<=1e-12:continue
                expected_count+=1;m=(a['case']==case)&(a['origin']==s['index'])&(a['arm']==b['name']);assert m.sum()==6
                np.testing.assert_array_equal(a['y'][m],np.array(b['public_received_temperature_K'])[1:7,s['target']]-np.array(ref['public_received_temperature_K'])[1:7,s['target']])
    assert expected_count==r['summary']['unique_doses']
    cm=dict(tp=0,fp=0,tn=0,fn=0);test_ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])])
    for key in sorted(set(test_ids)):
        mask=test_ids==key;active=max(abs(a['y'][mask]))>1e-4;positive=p[mask][0]>=.5
        cm['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
    assert cm==r['confusion']
    names=('zero','old_linear','old_saturating','ungated','gated')
    balanced_scores={}
    for key,s in r['scores'].items():
        mask=np.ones(len(x),bool) if key=='overall' else a[key.split(':')[0]]==key.split(':')[1]
        balanced_scores[key]={}
        for n in names:
            actual=np.mean([np.mean(abs(a['prediction_'+n][mask&(a['building']==b)]-a['y'][mask&(a['building']==b)])) for b in sorted(set(a['building'][mask]))]);assert abs(actual-s['mae'][n])<1e-12
            per_building=[];error=abs(a['prediction_'+n]-a['y'])
            for b in sorted(set(a['building'][mask])):
                states=set(zip(a['case'][mask&(a['building']==b)],a['origin'][mask&(a['building']==b)]))
                per_building.append(np.mean([np.mean(error[mask&(a['case']==c)&(a['origin']==i)]) for c,i in states]))
            balanced_scores[key][n]=float(np.mean(per_building))
    fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained');groups=['overall',*['window:'+w for w in ('arrival','unoccupied') if 'window:'+w in r['scores']]];loc=np.arange(len(groups))
    for j,(n,color) in enumerate(zip(names,['#aaa','#e68613','#3274a1','#8c6bb1','#238b45'])):ax.bar(loc+(j-2)*.15,[r['scores'][g]['mae'][n] for g in groups],width=.145,label=n,color=color)
    ax.set_xticks(loc,[g.split(':')[-1] for g in groups]);ax.set_ylabel('New-state contrast MAE (K)');ax.legend(fontsize=7,frameon=False,ncol=3);ax.spines[['top','right']].set_visible(False)
    for ext in ('pdf','png'):fig.savefig(OUT/('response_gate_errors.'+ext),dpi=170)
    plt.close(fig)
    audit=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),max_classifier_gradient=worst_gradient,max_amplitude_kkt=worst_kkt,new_unique_doses=expected_count,isolated_first_steps=int(isolated),audited_branches=audited_branches,checkpoint_balanced_scores=balanced_scores,figure_sha256=sha(OUT/'response_gate_errors.pdf'),checks='Training-only statistics/class labels and first-order optimality, frozen gated prediction formula, old prefix continuity, new reference CSV rows, command dedup, public delayed labels, unique-dose confusion and equal-building MAEs independently reconstructed.')
    write(OUT/'independent_audit.json',audit);print('RESPONSE_GATE_INDEPENDENT_AUDIT',json.dumps(audit),flush=True)

if __name__=='__main__':main()

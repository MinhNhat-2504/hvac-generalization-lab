"""Independent ensemble mathematics and public-label/metric reconstruction."""
import json
import numpy as np
from scipy.special import expit
from run_round2_deployment_gate import OUT,PARENT,PRIOR,read,verify,sha,write
from audit_round2_response_gate import phi
from audit_round2_bounded_gate import amp_predict


def main():
    verify();r=read(OUT/'verified_review.json');bundle=read(OUT/'model.json')
    assert r['model_sha256']==sha(OUT/'model.json') and r['predictions_sha256']==sha(OUT/'predictions.npz')
    parent=read(PARENT/'models.json')['models'];prior=read(PRIOR/'models.json')['models']
    assert bundle['members']==[dict(bounded=parent[k],reference=prior[k]) for k in sorted(parent)]
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    probabilities={k:[] for k in ('primary','bounded_logit','reference_gate')};amplitudes=[]
    for m in bundle['members']:
        b=m['bounded'];raw=phi(a['x']);z=(raw-np.array(b['mean']))/np.array(b['scale']);z[:,[9,10]]=np.maximum(-3.,np.minimum(3.,z[:,[9,10]]))
        train=np.array(b['train_z']);labels=np.array(b['labels']);states=np.array(b['states']);votes=[]
        for query in z:
            distances=np.sum((train-query)**2,axis=1)/18;candidates=[]
            for state in sorted(set(states)):
                ix=np.flatnonzero(states==state);j=ix[np.argmin(distances[ix])];candidates.append((float(distances[j]),str(state),int(j)))
            nearest=sorted(candidates,key=lambda p:(p[0],p[1]))[:3];logw=-np.array([p[0] for p in nearest])/.5
            w=np.exp(logw-max(logw));votes.append(float(w@labels[[p[2] for p in nearest]]/w.sum()))
        probabilities['primary'].append(votes)
        probabilities['bounded_logit'].append(np.full(len(z),b['constant']) if b['constant'] is not None else expit(np.column_stack([np.ones(len(z)),z])@np.array(b['weights'])))
        c=m['reference']['classifier'];rz=(raw-np.array(c['mean']))/np.array(c['scale'])
        probabilities['reference_gate'].append(np.full(len(z),c['constant']) if c['constant'] is not None else expit(np.column_stack([np.ones(len(z)),rz])@np.array(c['weights'])))
        assert b['amplitude']==m['reference']['amplitude'];amplitudes.append(amp_predict(b['amplitude'],a['x']))
    amplitude=np.mean(amplitudes,axis=0);pred=dict(zero=np.zeros(len(z)),ungated=amplitude)
    probabilities={k:np.mean(v,axis=0) for k,v in probabilities.items()}
    for k,p in probabilities.items():
        np.testing.assert_allclose(p,a['score_'+k],rtol=1e-12,atol=1e-12);pred[k]=np.where(p>=.5,amplitude,0.)
    for k,p in pred.items():np.testing.assert_allclose(p,a['prediction_'+k],rtol=1e-12,atol=1e-12)
    doses=0
    for case,digest in r['inputs'].items():
        assert sha(OUT/(case+'.json'))==digest;d=read(OUT/(case+'.json'))
        for s in d['states']:
            ref=s['branches'][0];seen=set()
            for b in s['branches']:
                signature=tuple((k,tuple(v)) for k,v in sorted(b['action'].items()))
                if signature in seen:continue
                seen.add(signature)
                if abs(b['delta_fraction'])<=1e-12:continue
                doses+=1;mask=(a['case']==case)&(a['origin']==s['index'])&(a['arm']==b['name']);assert mask.sum()==6
                expected=np.array(b['public_received_temperature_K'])[1:7,s['target']]-np.array(ref['public_received_temperature_K'])[1:7,s['target']]
                np.testing.assert_array_equal(expected,a['y'][mask])
    assert doses==r['summary']['unique_doses']
    ids=np.array([f'{c}@{o}@{b}' for c,o,b in zip(a['case'],a['origin'],a['arm'])]);state=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);active_states=set();active_buildings=set()
    for name,p in probabilities.items():
        cm=dict(tp=0,fp=0,tn=0,fn=0)
        for key in sorted(set(ids)):
            mask=ids==key;label=max(abs(a['y'][mask]))>1e-4;positive=p[mask][0]>=.5
            if label:active_states.add(state[mask][0]);active_buildings.add(a['building'][mask][0])
            cm['tp' if label and positive else 'fn' if label else 'fp' if positive else 'tn']+=1
        assert cm==r['confusions'][name]['counts']
    assert sorted(active_states)==r['summary']['active_states'] and sorted(active_buildings)==r['summary']['active_buildings']
    for group,row in r['metrics'].items():
        mask=np.ones(len(ids),bool) if group=='overall' else a[group.split(':')[0]]==group.split(':')[1]
        for name,p in pred.items():
            e=abs(p-a['y']);actual=float(np.mean([e[mask&(a['building']==b)].mean() for b in sorted(set(a['building'][mask]))]))
            assert abs(actual-row['mae'][name])<1e-12
    # Reconstruct qualification independently from saved predictions, not the saved booleans.
    cm=r['confusions']['primary']['counts'];recall=cm['tp']/(cm['tp']+cm['fn']) if cm['tp']+cm['fn'] else None;specificity=cm['tn']/(cm['tn']+cm['fp']) if cm['tn']+cm['fp'] else None
    best=lambda m:min(v for k,v in m['mae'].items() if k!='primary');overall=r['metrics']['overall']
    gates=dict(overall_10pct=best(overall)>0 and overall['mae']['primary']<=.9*best(overall),coverage=cm['tp']+cm['fn']>=3 and cm['tn']+cm['fp']>=10 and len(set(a['building']))>=3 and set(a['window'])=={'arrival','unoccupied'},active_state_coverage=len(active_states)>=3 and len(active_buildings)>=2,recall=recall is not None and recall>=.8,specificity=specificity is not None and specificity>=.8)
    for group,m in r['metrics'].items():
        if group.startswith(('building:','window:')) or group=='climate:phoenix':gates[group]=m['mae']['primary']<=1.05*best(m)
    assert gates==r['gates'] and all(gates.values())==r['passed']
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),model_copies_exact=True,doses_verified=doses,gates_recomputed=gates,checks='Exact six frozen member copies; independently reconstructed public18-feature transforms, distinct-state kernel votes, logistic scores, shared amplitudes, ensemble gating, public delayed contrasts, dose confusion, equal-building metrics and qualification. No model or threshold selection.'))
    print('DEPLOYMENT_INDEPENDENT_AUDIT_COMPLETE',doses,flush=True)

if __name__=='__main__':main()

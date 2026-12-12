"""Strict branch-integrity audit then fixed structural classifications only."""
import inspect
import json
import numpy as np
import review_round2_deployment_gate as oldreview
from run_round2_structural_transfer import OUT,ROOT,REPO,SCENARIOS,WINDOWS,window,verify,read,write,sha
from round2_structural_response import predict

def core():
    # Reuse the already audited branch/RNG/native/delivery/isolation verifier,
    # stop before its unrelated temperature-amplitude scoring machinery.
    source=inspect.getsource(oldreview.main);cut="    assert parts, 'No eligible support; retain cohort as insufficient'";assert source.count(cut)==1
    source=source.split(cut)[0];unused="bundle=read(OUT/'model.json');";assert source.count(unused)==1;source=source.replace(unused,'')
    source+='\n    return parts,cases,inputs,branches,alias_count,isolated\n'
    namespace=dict(oldreview.__dict__);namespace.update(OUT=OUT,ROOT=ROOT,REPO=REPO,SCENARIOS=SCENARIOS,WINDOWS=WINDOWS,window=window,verify=verify)
    exec(compile(source,__file__,'exec'),namespace);return namespace['main']()

def cm(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool);c=dict(tp=int(sum(y&p)),fn=int(sum(y&~p)),fp=int(sum(~y&p)),tn=int(sum(~y&~p)))
    return dict(counts=c,recall=None if not y.any() else c['tp']/int(sum(y)),specificity=None if y.all() else c['tn']/int(sum(~y)),accuracy=None if not len(y) else float(np.mean(y==p)))

def main():
    plan=verify();parts,cases,inputs,branches,aliases,isolated=core();receipts={};bundle=read(OUT/'comparator.json')
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];d=read(OUT/(key+'.json'))
        for state in d['states']:
            path=OUT/(key+f'@{state["index"]}.receipt.json');receipt=read(path);receipts[path.name]=sha(path)
            assert receipt['status']=='frozen_prediction_before_branches' and receipt['protocol_sha256']==sha(OUT/'protocol.json') and receipt['prediction_lock_sha256']==sha(OUT/'prediction_lock.json')
            assert receipt['target']==state['target'] and receipt['vav']==state['vav'] and receipt['window']==state['window']
            for arm,actual in zip(receipt['arms'],state['branches']):
                assert arm['name']==actual['name'] and arm['action']==actual['action'] and arm['valve_fraction']==actual['valve_fraction'] and arm['delta_fraction']==actual['delta_fraction']
                x=oldreview.public_features(state,d['public_prefix'],actual);np.testing.assert_array_equal(x,arm['public_x']);pred,contrast,score=predict(bundle,x[:1])
                for n,v in pred.items():assert bool(v[0])==arm['predicted_active'][n]
                assert float(contrast[0])==arm['proxy_contrast'] and float(score[0])==arm['frozen_score']
    if not parts:
        write(OUT/'verified_review.json',dict(status='complete_verified_insufficient',protocol_sha256=sha(OUT/'protocol.json'),cases=cases,inputs=inputs,receipts=receipts,passed=False,reason='No publiceligible unique doses; retain allcases, no replacement'));return
    a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);keys=sorted(set(ids));first=np.array([np.flatnonzero(ids==k)[0] for k in keys]);x=a['x'][first]
    truth=np.array([max(abs(a['y'][ids==k]))>1e-4 for k in keys]);pred,contrast,score=predict(bundle,x);states=np.array([f'{c}@{o}' for c,o in zip(a['case'][first],a['origin'][first])]);groups={'overall':np.ones(len(keys),bool)}
    labels={f:a[f][first] for f in ('building','window','climate')};labels['direction']=np.where(x[:,8]>x[:,2],'increase','decrease');labels['state']=states
    for field,values in labels.items():
        for v in sorted(set(values)):groups[field+':'+v]=values==v
    metrics={g:{n:cm(truth[m],p[m]) for n,p in pred.items()} for g,m in groups.items()}
    sensitivity={}
    for horizon in (5,10,15,20,25,30):
        yy=np.array([bool(abs(a['y'][(ids==k)&(a['x'][:,9]==horizon)][0])>1e-4) for k in keys]);sensitivity[str(horizon)]={g:{n:cm(yy[m],p[m]) for n,p in pred.items()} for g,m in groups.items()}
    overall=metrics['overall']['primary'];frozen=metrics['overall']['frozen_nearest'];active_states=set(states[truth]);active_buildings=set(labels['building'][truth]);flat=int(sum(~truth))
    gates=dict(recall=overall['recall'] is not None and overall['recall']>=.8,specificity=overall['specificity'] is not None and overall['specificity']>=.8,
        active_support=len(active_states)>=3 and len(active_buildings)>=2,flat_support=flat>=10,
        cohort_support=len(set(labels['building']))==3 and set(labels['window'])=={'arrival','unoccupied'},
        no_regression_frozen_recall=overall['recall'] is not None and frozen['recall'] is not None and overall['recall']>=frozen['recall']-.05,
        no_regression_frozen_specificity=overall['specificity'] is not None and frozen['specificity'] is not None and overall['specificity']>=frozen['specificity']-.05)
    for g,m in metrics.items():
        if g.startswith(('building:','window:')) or g=='climate:phoenix':
            for name in ('recall','specificity'):
                rate=m['primary'][name]
                if rate is not None:gates[g+':'+name]=rate>=.8
    np.savez_compressed(OUT/'public_labels.npz',**a,dose_ids=np.array(keys),dose_first=first,active_label=truth,**{'predicted_'+n:v for n,v in pred.items()},proxy_contrast=contrast,frozen_score=score)
    result=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sha(__file__),cohort_sha256=sha(OUT/'cohort.json'),prediction_lock_sha256=sha(OUT/'prediction_lock.json'),inputs=inputs,receipts=receipts,cases=cases,
        summary=dict(cases=len(cases),checkpoints=sum(c['states'] for c in cases),missing_windows=sum(len(c['absent_windows']) for c in cases),unique_doses=len(keys),active_doses=int(sum(truth)),flat_doses=flat,active_states=sorted(active_states),active_buildings=sorted(active_buildings),requested_branches=branches,aliases=aliases,isolated_first_steps=isolated),metrics=metrics,secondary_horizons=sensitivity,gates=gates,passed=all(gates.values()),public_labels_sha256=sha(OUT/'public_labels.npz'),scope=plan['scope'])
    write(OUT/'verified_review.json',result);print('STRUCTURAL_TRANSFER_REVIEW',json.dumps(dict(summary=result['summary'],overall=metrics['overall'],gates=gates,passed=result['passed'])),flush=True)

if __name__=='__main__':main()

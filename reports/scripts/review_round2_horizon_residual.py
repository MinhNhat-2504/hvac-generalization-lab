"""Recompute delayed residual learning and fixed forecast gates from saved data."""
import json
import numpy as np
from run_round2_horizon_residual import OUT,OLD,ALIGN,DIRECTIONAL,CASES,NAMES,plan,sha,write
from run_round2_schedule_forcing import ACTIVE,ANCHOR

PRIMARY='horizon_curve'
LEGACY=('persistence','linear','anchor','readout_only')
PRIOR=LEGACY+('shared_previous','directional_previous')


def metric(x):
    x=np.asarray(x);return dict(mae_K=float(abs(x).mean()),rmse_K=float(np.sqrt((x*x).mean())),bias_K=float(x.mean()),count=int(x.size))


def expected_tags(modes):
    out=[];previous=None;origin=None;direction=None
    for i,mode in enumerate(modes,1):
        if previous is not None and mode!=previous:origin=i;direction=0 if mode else 1
        out.append((direction,i-origin) if origin is not None and i-origin<7 else (-1,-1));previous=mode
    return np.asarray(out)


def validate_learning(data,arrays,modes):
    tags=expected_tags(modes)
    if not np.array_equal(tags,arrays['tags']):raise ValueError('Event-age tags differ from public mode')
    w=np.zeros_like(arrays['weights']);cov=np.full_like(w,10.);counts=np.zeros_like(arrays['counts']);check=None;last=-1
    for label in data['labels']:
        origin=label['origin'];index=label['label_index'];h=label['horizon'];direction=label['direction'];age=label['age']
        if index<last or index-origin!=h or not 1<=h<=7 or tuple(tags[origin-1])!=(direction,age):raise ValueError('Invalid delayed label provenance')
        if index>865 and check is None:check=(w.copy(),counts.copy())
        y=np.asarray(label['residual']);old=cov[direction,age,h-1];k=old/(.999+old)
        w[direction,age,h-1]+=k*(y-w[direction,age,h-1]);cov[direction,age,h-1]=(old-k*old)/.999;counts[direction,age,h-1]+=1;last=index
    if check is None:check=(w.copy(),counts.copy())
    if not np.array_equal(w,arrays['weights']) or not np.array_equal(cov,arrays['covariance']) or not np.array_equal(counts,arrays['counts']):raise ValueError('Saved learner differs from raw labels')
    if not np.array_equal(check[0],np.asarray(data['checkpoint']['weights'])) or not np.array_equal(check[1],np.asarray(data['checkpoint']['counts'])):raise ValueError('Checkpoint contains future labels')
    return dict(labels=len(data['labels']),checkpoint_min_labels=int(check[1].min()),checkpoint_max_labels=int(check[1].max()))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked horizon sources differ')
    pools={s:{} for s in ('overall','occupied','arrival','checkpoint','endpoint','effect','colder_SAT','higher_pressure')};cases=[];inputs={};profile={h:[] for h in range(7)}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')) or not d['old_control_exact'] or not d['aligned_baseline_exact'] or d['exact_scalar_steps']!=882:raise ValueError('Unverified curve output')
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')));scores={}
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a,np.load(OLD/(key+'.npz'),allow_pickle=False) as old,np.load(ALIGN/(key+'.npz'),allow_pickle=False) as aligned,np.load(DIRECTIONAL/(key+'.npz'),allow_pickle=False) as directional:
            ix=a['index'];pred=a['predictions'];target=old['targets']
            if not np.array_equal(ix,np.arange(1,882)) or pred.shape!=(881,3,target.shape[1]) or not np.isfinite(pred).all() or not np.array_equal(pred[:,0],aligned['predictions'][:,3]):raise ValueError('Curve prediction coverage differs')
            learned=validate_learning(d,a,old['age_mode'])
            masks=dict(overall=ix>=288,occupied=(ix>=288)&old['occupied'],arrival=(ix>=864)&(ix<=871),checkpoint=ix==865)
            allpred={n:pred[:,j] for j,n in enumerate(NAMES)}
            allpred.update({n:aligned['predictions'][:,j] for j,n in enumerate(LEGACY)})
            allpred.update(shared_previous=old['predictions'],directional_previous=directional['predictions'][:,3])
            for scope,mask in masks.items():
                scores[scope]={}
                for name,value in allpred.items():
                    error=(value[mask]-target[mask]).reshape(-1);scores[scope][name]=metric(error);pools[scope].setdefault(name,[]).append(error)
            profile[0].append(pred[ix==865,2].reshape(-1)-target[ix==865].reshape(-1))
        active=json.loads((ACTIVE/(key+'.json')).read_text());anchor=json.loads((ANCHOR/(key+'.json')).read_text());shared=json.loads((OLD/(key+'.json')).read_text());directional=json.loads((DIRECTIONAL/(key+'.json')).read_text())
        errors={s:{} for s in ('endpoint','effect','colder_SAT','higher_pressure')}
        for j,trial in enumerate(active['trials']):
            actual=np.asarray(trial['actual']);paths=np.asarray(d['paths'][j]);ref=np.asarray(d['paths'][0])
            if paths.shape!=(3,6,actual.shape[1]) or not np.isfinite(paths).all():raise ValueError('Curve path coverage differs')
            if j==0:
                for h in range(1,7):profile[h].append(paths[2,h-1]-actual[h-1])
            allpaths={n:paths[z] for z,n in enumerate(NAMES)}
            allpaths.update(trial['forecasts']);allpaths.update(anchor=np.asarray(anchor['paths'][j]),shared_previous=np.asarray(shared['branches'][j]['forecast']))
            allpaths.update({f'directional_prior_{z}':np.asarray(directional['paths'][j])[z] for z in range(4)})
            for name,value in allpaths.items():errors['endpoint'].setdefault(name,[]).append(np.asarray(value)[-1]-actual[-1])
            if j:
                truth=actual[-1]-np.asarray(active['trials'][0]['actual'])[-1];oldresponse=np.asarray(anchor['paths'][j])-np.asarray(anchor['paths'][0])
                for z,name in enumerate(NAMES):
                    response=paths[z]-ref[z]
                    if not np.allclose(response,oldresponse,atol=3e-12,rtol=0):raise ValueError('Separated old response changed')
                    error=response[-1]-truth;errors['effect'].setdefault(name,[]).append(error);errors[trial['name']].setdefault(name,[]).append(error)
                error=oldresponse[-1]-truth;errors['effect'].setdefault('anchor',[]).append(error);errors[trial['name']].setdefault('anchor',[]).append(error)
        for scope,rows in errors.items():
            scores[scope]={}
            for name,values in rows.items():
                error=np.concatenate(values);scores[scope][name]=metric(error);pools[scope].setdefault(name,[]).append(error)
        cases.append(dict(case=key,scores=scores,learning=learned))
    summary={s:{n:metric(np.concatenate(v)) for n,v in values.items()} for s,values in pools.items()}
    gates={s:summary[s][PRIMARY]['mae_K']<=.95*min(summary[s][n]['mae_K'] for n in PRIOR) for s in ('overall','occupied','arrival')}
    endpointprior=[n for n in summary['endpoint'] if n not in NAMES]
    gates.update(per_case_overall=all(c['scores']['overall'][PRIMARY]['mae_K']<=1.01*min(c['scores']['overall'][n]['mae_K'] for n in PRIOR) for c in cases),
        per_case_arrival=all(c['scores']['arrival'][PRIMARY]['mae_K']<=1.05*min(c['scores']['arrival'][n]['mae_K'] for n in PRIOR) for c in cases),
        checkpoint_legacy=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=.75*min(c['scores']['checkpoint'][n]['mae_K'] for n in LEGACY) for c in cases),
        checkpoint_latest=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=1.05*min(c['scores']['checkpoint'][n]['mae_K'] for n in ('shared_previous','directional_previous')) for c in cases),
        endpoint=summary['endpoint'][PRIMARY]['mae_K']<=.95*min(summary['endpoint'][n]['mae_K'] for n in endpointprior),
        per_case_endpoint=all(c['scores']['endpoint'][PRIMARY]['mae_K']<=1.05*min(c['scores']['endpoint'][n]['mae_K'] for n in endpointprior) for c in cases))
    for scope in ('effect','colder_SAT','higher_pressure'):gates['retain_'+scope]=summary[scope][PRIMARY]['mae_K']<=1.01*summary[scope]['anchor']['mae_K']+1e-12
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=summary,cases=cases,gates=gates,primary=PRIMARY,forecast_qualified=all(gates.values()),
        reference_horizon=[dict(minutes=h*5,metrics=metric(np.concatenate(v))) for h,v in profile.items()],
        scope='Fixed public-only delayed residual curves on four exposed prefixes/reused targets; signed model-error curves, not physically identified heat response or independent controller/comfort evidence.')
    write(OUT/'verified_review.json',review);print(json.dumps(dict(metrics=summary,gates=gates,learning=[c['learning'] for c in cases],reference_horizon=review['reference_horizon']),indent=2))


if __name__=='__main__':main()

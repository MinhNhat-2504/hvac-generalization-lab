"""Independent fixed-factorial review, with action-specific retention gates."""
import json
import numpy as np
from run_round2_directional_heads import OUT,OLD,CASES,NAMES,plan,sha,write
from run_round2_schedule_forcing import OLD as ALIGN,ANCHOR,ACTIVE

PRIMARY='directional_separated'
FACTUAL_PRIOR=('persistence','linear','anchor','readout_only','shared_coupled')
LEGACY=FACTUAL_PRIOR[:-1]


def metric(x):
    x=np.asarray(x);return dict(mae_K=float(abs(x).mean()),rmse_K=float(np.sqrt((x*x).mean())),count=int(x.size))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked sources changed')
    pooled={s:{} for s in ('overall','occupied','arrival','checkpoint','endpoint','effect','colder_SAT','higher_pressure')};cases=[];inputs={}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')) or not d['old_control_exact'] or d['exact_scalar_steps']!=882:raise ValueError('Unverified heads output')
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')));scores={}
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a,np.load(OLD/(key+'.npz'),allow_pickle=False) as old,np.load(ALIGN/(key+'.npz'),allow_pickle=False) as prior:
            ix=a['index'];pred=a['predictions'];target=old['targets']
            if not np.array_equal(ix,np.arange(1,882)) or pred.shape!=(881,4,target.shape[1]) or not np.isfinite(pred).all() or not np.array_equal(pred[:,0],old['predictions']):raise ValueError('Head prediction coverage differs')
            change=np.diff(old['age_mode'])[:-1]
            expected=np.column_stack([np.cumsum(np.r_[0,0,change>0]),np.cumsum(np.r_[0,0,change<0])])
            if not np.array_equal(a['events'],expected):raise ValueError('Directional labels not delayed')
            for z,name in enumerate(('on','off')):
                if not np.isfinite(a[name]).all() or (a[name]<0).any() or np.any(np.diff(a[name],axis=0)[np.diff(expected[:,z])==0]!=0):raise ValueError('Direction updated without own label')
            masks=dict(overall=ix>=288,occupied=(ix>=288)&old['occupied'],arrival=(ix>=864)&(ix<=871),checkpoint=ix==865)
            for scope,mask in masks.items():
                scores[scope]={};allpred={n:pred[:,j] for j,n in enumerate(NAMES)}
                allpred.update({n:prior['predictions'][:,j] for j,n in enumerate(LEGACY)})
                for name,values in allpred.items():
                    error=(values[mask]-target[mask]).reshape(-1);scores[scope][name]=metric(error);pooled[scope].setdefault(name,[]).append(error)
        active=json.loads((ACTIVE/(key+'.json')).read_text());anchor=json.loads((ANCHOR/(key+'.json')).read_text())
        rows={s:{} for s in ('endpoint','effect','colder_SAT','higher_pressure')}
        for j,trial in enumerate(active['trials']):
            actual=np.asarray(trial['actual']);paths=np.asarray(d['paths'][j]);reference=np.asarray(d['paths'][0])
            if paths.shape!=(4,6,actual.shape[1]) or not np.isfinite(paths).all():raise ValueError('Invalid projected heads')
            for m,name in enumerate(NAMES):rows['endpoint'].setdefault(name,[]).append(paths[m,-1]-actual[-1])
            for name,path in {**trial['forecasts'],'anchor':anchor['paths'][j]}.items():rows['endpoint'].setdefault(name,[]).append(np.asarray(path)[-1]-actual[-1])
            if j:
                truth=actual[-1]-np.asarray(active['trials'][0]['actual'])[-1]
                oldeffect=np.asarray(anchor['paths'][j])-np.asarray(anchor['paths'][0])
                for m,name in enumerate(NAMES):
                    effect=paths[m]-reference[m]
                    if name.endswith('separated') and not np.allclose(effect,oldeffect,atol=3e-12,rtol=0):raise ValueError('Separated response not retained')
                    error=effect[-1]-truth;rows['effect'].setdefault(name,[]).append(error);rows[trial['name']].setdefault(name,[]).append(error)
                error=oldeffect[-1]-truth;rows['effect'].setdefault('anchor',[]).append(error);rows[trial['name']].setdefault('anchor',[]).append(error)
        for scope,values in rows.items():
            scores[scope]={}
            for name,errors in values.items():
                error=np.concatenate(errors);scores[scope][name]=metric(error);pooled[scope].setdefault(name,[]).append(error)
        c=d['checkpoint'];cases.append(dict(case=key,scores=scores,events=c['events'],on_median_K=float(np.median(c['on'])),off_median_K=float(np.median(c['off']))))
    summary={s:{n:metric(np.concatenate(v)) for n,v in values.items()} for s,values in pooled.items()}
    gates={s:summary[s][PRIMARY]['mae_K']<=.95*min(summary[s][n]['mae_K'] for n in FACTUAL_PRIOR) for s in ('overall','occupied','arrival')}
    endpointprior=[n for n in summary['endpoint'] if n not in NAMES or n=='shared_coupled']
    gates.update(per_case_overall=all(c['scores']['overall'][PRIMARY]['mae_K']<=1.01*min(c['scores']['overall'][n]['mae_K'] for n in FACTUAL_PRIOR) for c in cases),
        per_case_arrival=all(c['scores']['arrival'][PRIMARY]['mae_K']<=1.05*min(c['scores']['arrival'][n]['mae_K'] for n in FACTUAL_PRIOR) for c in cases),
        checkpoint_legacy=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=.75*min(c['scores']['checkpoint'][n]['mae_K'] for n in LEGACY) for c in cases),
        checkpoint_latest=all(c['scores']['checkpoint'][PRIMARY]['mae_K']<=1.05*c['scores']['checkpoint']['shared_coupled']['mae_K'] for c in cases),
        endpoint=summary['endpoint'][PRIMARY]['mae_K']<=.95*min(summary['endpoint'][n]['mae_K'] for n in endpointprior),
        per_case_endpoint=all(c['scores']['endpoint'][PRIMARY]['mae_K']<=1.05*min(c['scores']['endpoint'][n]['mae_K'] for n in endpointprior) for c in cases))
    for scope in ('effect','colder_SAT','higher_pressure'):gates['retain_'+scope]=summary[scope][PRIMARY]['mae_K']<=1.01*summary[scope]['anchor']['mae_K']+1e-12
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=summary,cases=cases,gates=gates,primary=PRIMARY,forecast_qualified=all(gates.values()),
        scope='Fixed2x2 exposed forecast ablation. Separated action response retained algebraically, not newly identified or independently improved. No changedcontroller, comfort claim or notebook qualification.')
    write(OUT/'verified_review.json',review);print(json.dumps(dict(metrics=summary,gates=gates,cases=[dict(case=c['case'],on=c['on_median_K'],off=c['off_median_K']) for c in cases]),indent=2))


if __name__=='__main__':main()

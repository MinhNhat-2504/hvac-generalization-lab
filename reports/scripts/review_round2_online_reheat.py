"""Report all frozen predictive gates; never promote a notebook."""
import json
import numpy as np
from run_round2_online_reheat import OUT,REPO,CASES,NAMES,STEPS,sha,write


def metric(x):
    x=np.asarray(x)
    return dict(n=int(x.size),mae=None if not x.size else float(np.mean(abs(x))),
                max_abs_K=None if not x.size else float(np.max(abs(x))))


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for n,digest in protocol['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Frozen source differs '+n)
    pooled={};cases=[];inputs={};active=[];path_pool={};spread=[]
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text());inputs[key]=sha(p)
        if d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Replay provenance differs')
        if d['exact_scalar_steps']!=STEPS or d['old_aligned_exact_frames']!=881:raise ValueError('V12 parity missing')
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
            ix=a['index'];pred=a['predictions'];target=a['targets'];n=target.shape[1]
            if not np.array_equal(ix,np.arange(1,STEPS)) or pred.shape!=(STEPS-1,5,n) or not np.isfinite(pred).all():raise ValueError('Finite coverage failed')
            errors=pred-target[:,None,:];occupied=(ix>=288)&a['occupied'];overall=ix>=288
            heat=occupied[:,None]&a['heating'];masks=dict(overall=overall,occupied=occupied,occupied_reheat=heat,arrival=(ix>=864)&(ix<=871),temporal_extension=ix>=882)
            scores={}
            for label,mask in masks.items():
                scores[label]={}
                for j,name in enumerate(NAMES):
                    e=errors[:,j][mask].reshape(-1);scores[label][name]=metric(e);pooled.setdefault(label,{}).setdefault(name,[]).append(e)
            if not np.array_equal(a['path_origins'],np.arange(864,876)) or a['paths'].shape!=(12,3,6,n):raise ValueError('Path coverage failed')
            for j,name in enumerate(NAMES[2:]):
                e=a['paths'][:,j,-1]-a['path_targets'][:,-1]
                if not np.isfinite(e).all():raise ValueError('Nonfinite future path')
                path_pool.setdefault(name,[]).append(e.reshape(-1))
            active.append(a['ready'][heat]);spread.append(a['spread_K'][heat])
            cases.append(dict(case=key,scores=scores,eligible_updates_per_region=a['count'].tolist(),heat_changes_per_region=a['excited'].tolist(),
                active_occupied_reheat=int(a['ready'][heat].sum()),occupied_reheat_region_steps=int(heat.sum())))
    summary={k:{name:metric(np.concatenate(v)) for name,v in rows.items()} for k,rows in pooled.items()}
    endpoint={name:metric(np.concatenate(v)) for name,v in path_pool.items()}
    active=np.concatenate(active);spread=np.concatenate(spread);primary='saturating_reheat';comparators=NAMES[:-1]
    def best(rows):return min(rows[n]['mae'] for n in comparators)
    gates={f'pooled_{label}':summary[label][primary]['mae'] is not None and summary[label][primary]['mae']<=.95*best(summary[label]) for label in ('overall','occupied','occupied_reheat')}
    gates['arrival']=summary['arrival'][primary]['mae']<=best(summary['arrival'])
    for label,tolerance in (('overall',1.01),('occupied',1.05),('arrival',1.05)):
        gates['per_case_'+label]=all(c['scores'][label][primary]['mae']<=tolerance*best(c['scores'][label]) for c in cases)
    gates['endpoint']=endpoint[primary]['mae']<=1.05*min(endpoint[n]['mae'] for n in NAMES[2:-1])
    gates['active_coverage']=bool(active.size and active.mean()>=.01)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=summary,endpoint_30min=endpoint,cases=cases,gates=gates,forecast_screen_pass=all(gates.values()),
        active_occupied_reheat_fraction=float(active.mean()) if active.size else 0.,hypothesis_spread_K=metric(spread),
        interpretation='Predictive effective scale/shape only; confounded with changing thermal background and room response. No identified physical Kv or discharge threshold, no causal actuator-response validation, independent building cohort, changed V12 command, comfort gain or notebook.')
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(metrics=summary,endpoint=endpoint,gates=gates),indent=2))


if __name__=='__main__':main()

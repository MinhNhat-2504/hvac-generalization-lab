"""Recompute locked state/occupancy scores from saved arrays; no winner selection."""
import json
import numpy as np
from run_round2_channel_alignment import OUT, CASES, STEPS, plan, sha, write


def metrics(errors):
    return dict(mae=float(np.mean(abs(errors))),rmse=float(np.sqrt(np.mean(errors**2))),bias=float(np.mean(errors)),count=int(errors.size))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked sources differ')
    pooled={s:{} for s in ('overall','arrival','occupied','occupancy_all','occupancy_endpoint')};cases=[];inputs={}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Unverified arrays')
        if d['exact_scalar_steps']!=STEPS or d['exact_anchor_frames']!=865:raise ValueError('Replay incomplete')
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')))
        scores={}
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
            ix=a['index'];pred=a['predictions'];target=a['targets'];occ=a['occupied']
            if not np.array_equal(ix,np.arange(1,STEPS)) or not np.isfinite(pred).all():raise ValueError('Prediction coverage differs')
            masks=dict(overall=ix>=288,arrival=(ix>=864)&(ix<=871),occupied=(ix>=288)&occ)
            for label,mask in masks.items():
                scores[label]={}
                for j,name in enumerate(d['models']):
                    error=(pred[mask,j]-target[mask]).reshape(-1);scores[label][name]=metrics(error)
                    pooled[label].setdefault(name,[]).append(error)
            counts=a['public_counts'];origins=np.arange(864,876)
            future=np.array([counts[t+1:t+7] for t in origins]);cp=a['occupancy_predictions'][origins]
            if cp.shape!=(12,3,6) or future.shape!=(12,6):raise ValueError('Occupancy target coverage')
            for label,endpoint in (('occupancy_all',False),('occupancy_endpoint',True)):
                scores[label]={}
                for j,name in enumerate(d['occupancy_models']):
                    error=cp[:,j]-future
                    if endpoint:error=error[:,-1]
                    error=error.reshape(-1);scores[label][name]=metrics(error);pooled[label].setdefault(name,[]).append(error)
            scores['checkpoint865']={name:metrics(pred[ix==865,j]-target[ix==865]) for j,name in enumerate(d['models'])}
        cases.append(dict(case=key,scores=scores))
    summary={s:{n:metrics(np.concatenate(v)) for n,v in rows.items()} for s,rows in pooled.items()}
    prior=('persistence','linear','anchor');occprior=('persistence','last_increment')
    gates=dict(state_overall=summary['overall']['aligned']['mae']<=.95*min(summary['overall'][n]['mae'] for n in prior),
        state_arrival=summary['arrival']['aligned']['mae']<=.95*min(summary['arrival'][n]['mae'] for n in prior),
        state_per_case=all(c['scores']['overall']['aligned']['mae']<=1.01*min(c['scores']['overall'][n]['mae'] for n in prior) for c in cases),
        state_arrival_per_case=all(c['scores']['arrival']['aligned']['mae']<=1.05*min(c['scores']['arrival'][n]['mae'] for n in prior) for c in cases),
        occupancy_all=summary['occupancy_all']['three_increment_mean']['mae']<=.95*min(summary['occupancy_all'][n]['mae'] for n in occprior),
        occupancy_endpoint=summary['occupancy_endpoint']['three_increment_mean']['mae']<=.95*min(summary['occupancy_endpoint'][n]['mae'] for n in occprior),
        occupancy_per_case=all(all(c['scores'][s]['three_increment_mean']['mae']<=1.05*min(c['scores'][s][n]['mae'] for n in occprior) for s in ('occupancy_all','occupancy_endpoint')) for c in cases))
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=summary,cases=cases,gates=gates,state_screen_pass=all(v for k,v in gates.items() if k.startswith('state_')),
        occupancy_screen_pass=all(v for k,v in gates.items() if k.startswith('occupancy_')),
        scope='Two separate exposed diagnostic screens, no efficacy/control/notebook qualification. Four weather cases contain only two distinct building occupancy histories.')
    write(OUT/'verified_review.json',review)
    print(json.dumps(dict(metrics=summary,gates=gates),indent=2))


if __name__=='__main__':main()

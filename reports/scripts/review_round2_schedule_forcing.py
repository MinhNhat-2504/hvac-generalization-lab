"""Independent saved-array review of the fixed public-mode forcing predictor."""
import json
import numpy as np
from run_round2_schedule_forcing import OUT,OLD,ANCHOR,ACTIVE,CASES,plan,sha,write


def metric(x):
    x=np.asarray(x);return dict(mae_K=float(abs(x).mean()),rmse_K=float(np.sqrt((x*x).mean())),bias_K=float(x.mean()),count=int(x.size))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Source/protocol changed')
    groups={s:{} for s in ('overall','occupied','arrival','checkpoint','endpoint','effect')};cases=[];inputs={}
    names=('persistence','linear','anchor','readout_only')
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Unverified schedule arrays')
        if d['exact_scalar_steps']!=882 or d['exact_old_prediction_frames']!=881 or not d['inherited_gain_exact']:raise ValueError('Replay incomplete')
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')));scores={}
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a,np.load(OLD/(key+'.npz'),allow_pickle=False) as old:
            ix=a['index'];pred=a['predictions'];target=a['targets']
            if not np.array_equal(ix,np.arange(1,882)) or not np.array_equal(target,old['targets']) or not np.isfinite(pred).all():raise ValueError('Prediction coverage differs')
            events=np.cumsum(np.r_[0,0,np.diff(a['age_mode'])[:-1]!=0])
            if not np.array_equal(events,a['events']) or (a['coefficient']<0).any() or not np.isfinite(a['coefficient']).all():raise ValueError('Delayed event updates differ')
            stable=np.diff(events)==0
            if not np.array_equal(np.diff(a['coefficient'],axis=0)[stable],np.zeros_like(np.diff(a['coefficient'],axis=0)[stable])):raise ValueError('Coefficient changed without observed event label')
            masks=dict(overall=ix>=288,occupied=(ix>=288)&a['occupied'],arrival=(ix>=864)&(ix<=871),checkpoint=ix==865)
            for label,mask in masks.items():
                scores[label]={}
                for j,name in enumerate(names+('schedule',)):
                    prediction=pred if name=='schedule' else old['predictions'][:,j]
                    error=(prediction[mask]-target[mask]).reshape(-1);scores[label][name]=metric(error);groups[label].setdefault(name,[]).append(error)
        active=json.loads((ACTIVE/(key+'.json')).read_text());anchor=json.loads((ANCHOR/(key+'.json')).read_text())
        endpoint={};effects={};actual0=np.array(active['trials'][0]['actual']);new0=np.array(d['branches'][0]['forecast']);anchor0=np.array(anchor['paths'][0])
        for j,trial in enumerate(active['trials']):
            actual=np.array(trial['actual']);new=np.array(d['branches'][j]['forecast'])
            if new.shape!=actual.shape or not np.isfinite(new).all():raise ValueError('Branch prediction coverage differs')
            allpaths={**trial['forecasts'],'anchor':anchor['paths'][j],'schedule':new}
            for name,path in allpaths.items():endpoint.setdefault(name,[]).append(np.array(path)[-1]-actual[-1])
            if j:
                truth=actual[-1]-actual0[-1]
                effects.setdefault('anchor',[]).append((np.array(anchor['paths'][j])[-1]-anchor0[-1])-truth)
                effects.setdefault('schedule',[]).append((new[-1]-new0[-1])-truth)
        for label,rows in (('endpoint',endpoint),('effect',effects)):
            scores[label]={}
            for name,values in rows.items():
                error=np.concatenate(values);scores[label][name]=metric(error);groups[label].setdefault(name,[]).append(error)
        c=d['checkpoint'];cases.append(dict(case=key,scores=scores,learned_events_before_checkpoint=c['events'],
            checkpoint_coefficient_median_K=float(np.median(c['coefficient'])),checkpoint_coefficient_min_K=float(min(c['coefficient'])),checkpoint_coefficient_max_K=float(max(c['coefficient']))))
    summary={s:{n:metric(np.concatenate(v)) for n,v in rows.items()} for s,rows in groups.items()}
    gates={s:summary[s]['schedule']['mae_K']<=.95*min(summary[s][n]['mae_K'] for n in names) for s in ('overall','occupied','arrival')}
    gates.update(per_case_overall=all(c['scores']['overall']['schedule']['mae_K']<=1.01*min(c['scores']['overall'][n]['mae_K'] for n in names) for c in cases),
        per_case_arrival=all(c['scores']['arrival']['schedule']['mae_K']<=1.05*min(c['scores']['arrival'][n]['mae_K'] for n in names) for c in cases),
        checkpoint=all(c['scores']['checkpoint']['schedule']['mae_K']<=.75*min(c['scores']['checkpoint'][n]['mae_K'] for n in names) for c in cases),
        endpoint=summary['endpoint']['schedule']['mae_K']<=.95*min(v['mae_K'] for n,v in summary['endpoint'].items() if n!='schedule'),
        per_case_endpoint=all(c['scores']['endpoint']['schedule']['mae_K']<=1.05*min(v['mae_K'] for n,v in c['scores']['endpoint'].items() if n!='schedule') for c in cases),
        response_retained=summary['effect']['schedule']['mae_K']<=1.01*summary['effect']['anchor']['mae_K'])
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        metrics=summary,cases=cases,gates=gates,forecast_qualified=all(gates.values()),
        scope='Prequential public-mode predictor on four exposed prefixes and reused held-action targets, not independent transfer, true heat identification or comfort/controller qualification.')
    write(OUT/'verified_review.json',review);print(json.dumps(dict(metrics=summary,gates=gates,cases=[dict(case=c['case'],events=c['learned_events_before_checkpoint'],coefficient_median=c['checkpoint_coefficient_median_K']) for c in cases]),indent=2))


if __name__=='__main__':main()

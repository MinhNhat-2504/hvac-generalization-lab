"""Recompute direct-model metrics on identical saved targets, never pooled old means."""
import json
import numpy as np
from run_round2_direct_forcing import OUT,OLD,CASES,REPO,sha,write,plan
from run_round2_hybrid_forecast import OUT as HYBRID,OLD as POINTS

PRIOR=('persistence','linear','legacy','dynamic','damped','hybrid')


def metric(x):
    v=np.concatenate(x)
    if not v.size or not np.isfinite(v).all():raise ValueError('Incomplete finite coverage')
    return dict(mae_K=float(np.mean(abs(v))),rmse_K=float(np.sqrt(np.mean(v**2))))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Frozen direct model/source differs')
    groups={key:{} for key in ('overall','occupied','endpoint','background','response')};cases=[];sources={};informative=0
    for case in CASES:
        key='__'.join(case);meta=json.loads((OUT/(key+'.json')).read_text());frozen=json.loads((OLD/(key+'.json')).read_text())
        if meta['protocol_sha256']!=sha(OUT/'protocol.json') or meta['arrays_sha256']!=sha(OUT/(key+'.npz')) or meta['original_case_sha256']!=sha(OLD/(key+'.json')):raise ValueError('Evidence hash mismatch')
        if meta['status']!='complete_exact_replay' or meta['exact_original_prefix_steps']!=865 or not meta['original_branch_targets_unchanged']:raise ValueError('Replay incomplete')
        row=dict(building=case[0],weather=case[1],overall={},occupied={},endpoint={},background={},response={})
        with np.load(POINTS/(key+'.npz'),allow_pickle=False) as old,np.load(HYBRID/(key+'.npz'),allow_pickle=False) as hybrid,np.load(OUT/(key+'.npz'),allow_pickle=False) as z:
            index=z['index'];n=len(index)
            if not np.array_equal(index,np.arange(1,866)) or not np.array_equal(index,old['index'][:n]):raise ValueError('Causal frame/coverage mismatch')
            score=index>=288;occ=score & old['occupied'][:n];p=old['predictions'][:n];target=old['targets'][:n]
            preds={name:p[:,j,:] for j,name in enumerate(PRIOR[:4])};preds.update(damped=p[:,1,:],hybrid=hybrid['hybrid'][:n],direct=z['predictions'])
            for name,value in preds.items():
                e=value-target
                for group,mask in (('overall',score),('occupied',occ)):
                    err=e[mask].ravel();groups[group].setdefault(name,[]).append(err);row[group][name]=metric([err])
            row['gain_median']={name:float(np.median(z['gain'][:,j])) for j,name in enumerate(('air','reheat','outside','occupancy'))}
            row['excitation_energy']={name:float(np.sum(z['excitation'][:,j])) for j,name in enumerate(('air','reheat','outside','occupancy'))}
        a0=np.asarray(frozen['trials'][0]['actual']);effect=0.;local={g:{} for g in ('endpoint','background','response')}
        for j,trial in enumerate(frozen['trials']):
            actual=np.asarray(trial['actual']);effect=max(effect,float(np.mean(abs(actual[-1]-a0[-1]))))
            paths={k:np.asarray(v) for k,v in trial['forecasts'].items()};paths['direct']=np.asarray(meta['paths'][j])
            for name,value in paths.items():
                if value.shape!=actual.shape or not np.isfinite(value).all():raise ValueError('Invalid candidate trajectory')
                e=value[-1]-actual[-1];local['endpoint'].setdefault(name,[]).append(e)
                if j==0:local['background'].setdefault(name,[]).append(e)
                else:
                    base=np.asarray(meta['paths'][0]) if name=='direct' else np.asarray(frozen['trials'][0]['forecasts'][name])
                    e=(value[-1]-base[-1])-(actual[-1]-a0[-1]);local['response'].setdefault(name,[]).append(e)
            if j>0:local['response'].setdefault('zero',[]).append(-(actual[-1]-a0[-1]))
        for group,models in local.items():
            for name,errors in models.items():
                groups[group].setdefault(name,[]).extend(errors);row[group][name]=metric(errors)
        informative+=effect>=.02;row['actual_action_effect_K']=effect;cases.append(row);sources[key]=dict(json_sha256=sha(OUT/(key+'.json')),arrays_sha256=meta['arrays_sha256'])
    summary={group:{name:metric(v) for name,v in models.items()} for group,models in groups.items()}
    best=lambda d,names=PRIOR:min(d[k]['mae_K'] for k in names)
    gates=dict(one_step_overall=summary['overall']['direct']['mae_K']<=.95*best(summary['overall']),
        one_step_occupied=summary['occupied']['direct']['mae_K']<=.95*best(summary['occupied']),
        no_case_one_step_regression=all(c['overall']['direct']['mae_K']<=1.01*best(c['overall']) for c in cases),
        endpoint=summary['endpoint']['direct']['mae_K']<=.95*best(summary['endpoint']),
        no_case_endpoint_regression=all(c['endpoint']['direct']['mae_K']<=1.05*best(c['endpoint']) for c in cases),
        informative_action_cases=informative>=2,background=summary['background']['direct']['mae_K']<=.95*best(summary['background']),
        response=summary['response']['direct']['mae_K']<=.95*best(summary['response'],(*PRIOR,'zero')))
    result=dict(status='complete_verified',forecast_qualified=all(gates.values()),gates=gates,protocol_sha256=sha(OUT/'protocol.json'),sources=sources,cases=cases,
        metrics=summary,scope='Common prefixes indices288..865, horizons1and7; four reused active states. All labels are past public observations; private branch targets evaluation-only. No model-based control or independent confirmation.')
    write(OUT/'verified_review.json',result)
    lines=['# Direct forcing forecast audit','',result['scope'],'','| Predictor | Overall MAE K | Occupied MAE K | Reference30min MAE K | All30min MAE K | Response MAE K |','|---|---:|---:|---:|---:|---:|']
    for name in (*PRIOR,'direct'):
        values=' | '.join(f"{summary[g][name]['mae_K']:.6f}" for g in ('overall','occupied','background','endpoint','response'))
        lines.append('| '+name+' | '+values+' |')
    lines+=['','Forecast qualification: '+str(result['forecast_qualified']),'',json.dumps(gates,indent=2)]
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(dict(status=result['status'],gates=gates,metrics=summary),indent=2))


if __name__=='__main__':main()

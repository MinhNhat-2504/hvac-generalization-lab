"""Recompute forecast gates from saved predictions, not worker summaries."""
import json
from pathlib import Path
import numpy as np
from run_round2_room_dynamics import OUT,ROOT,REPO,CASES,sha,write,plan


def metrics(error):
    if error.size==0 or not np.isfinite(error).all():raise ValueError('Incomplete finite prediction coverage')
    return dict(mae_K=float(np.mean(abs(error))),rmse_K=float(np.sqrt(np.mean(error**2))))


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol!=json.loads(json.dumps(plan())):raise ValueError('Locked sources differ')
    rows=[];pooled={};occupied={};endpoints={};effect_errors={}
    for building,weather in CASES:
        key=building+'__'+weather;path=OUT/(key+'.json');d=json.loads(path.read_text());arrays=path.with_suffix('.npz')
        if d['protocol_sha256']!=sha(OUT/'protocol.json') or d['arrays_sha256']!=sha(arrays):raise ValueError('Evidence hash differs')
        if d['original_csv_sha256']!=sha(ROOT/'results/training'/f'{key}__V12.csv'):raise ValueError('Original replay CSV differs')
        if d['steps']!=2016 or d['exact_action_shadow_steps']!=2016 or d['exact_original_scalar_steps']!=2016:raise ValueError('Incomplete replay')
        with np.load(arrays,allow_pickle=False) as z:
            if not np.array_equal(z['index'],np.arange(1,2016)):raise ValueError('Missing forecast frames')
            if z['predictions'].shape!=(2015,4,z['targets'].shape[1]):raise ValueError('Wrong forecast dimensions')
            if np.max(abs(z['targets']-z['physical_pre']))>1e-4:raise ValueError('Sensor-age assertion differs')
            mask=z['index']>=288;occ=mask & z['occupied'];errors=z['predictions']-z['targets'][:,None,:]
            case=dict(building=building,weather=weather,one_step={},endpoint={},action_effect_K=0.)
            for j,name in enumerate(d['models']):
                e=errors[mask,j,:].ravel();o=errors[occ,j,:].ravel()
                pooled.setdefault(name,[]).append(e);occupied.setdefault(name,[]).append(o)
                case['one_step'][name]=dict(overall=metrics(e),occupied=metrics(o))
        trials=d['branches']['trials']
        if len(trials)!=3 or not 864<=d['branches']['index']<2016:raise ValueError('Wrong branch budget')
        actual0=np.asarray(trials[0]['actual']);shape=actual0.shape
        if shape!=(6,errors.shape[2]):raise ValueError('Incomplete branch')
        for trial in trials:
            actual=np.asarray(trial['actual'])
            if actual.shape!=shape or not np.isfinite(actual).all():raise ValueError('Branch shape/coverage differs')
            case['action_effect_K']=max(case['action_effect_K'],float(np.mean(abs(actual[-1]-actual0[-1]))))
            for name,prediction in trial['forecasts'].items():
                pred=np.asarray(prediction)
                if pred.shape!=shape or not np.isfinite(pred).all():raise ValueError('Missing forecast branch')
                e=pred[-1]-actual[-1]
                endpoints.setdefault(name,[]).append(e)
                case['endpoint'].setdefault(name,[]).append(e)
        case['endpoint']={k:metrics(np.concatenate(v)) for k,v in case['endpoint'].items()}
        # Supplementary descriptive diagnostic; never changes frozen gates.
        for trial in trials[1:]:
            effect=np.asarray(trial['actual'])[-1]-actual0[-1]
            for name,prediction in trial['forecasts'].items():
                predicted_effect=np.asarray(prediction)[-1]-np.asarray(trials[0]['forecasts'][name])[-1]
                effect_errors.setdefault(name,[]).append(predicted_effect-effect)
        rows.append(case)
    overall={k:metrics(np.concatenate(v)) for k,v in pooled.items()}
    occ={k:metrics(np.concatenate(v)) for k,v in occupied.items()}
    endpoint={k:metrics(np.concatenate(v)) for k,v in endpoints.items()}
    old=['persistence','linear','legacy'];best=lambda m:min(m[k]['mae_K'] for k in old)
    gates=dict(one_step_overall=overall['dynamic']['mae_K']<=.95*best(overall),
        one_step_occupied=occ['dynamic']['mae_K']<=.95*best(occ),
        no_case_one_step_regression=all(r['one_step']['dynamic']['overall']['mae_K']<=1.01*min(r['one_step'][k]['overall']['mae_K'] for k in old) for r in rows),
        endpoint=endpoint['dynamic']['mae_K']<=.95*best(endpoint),
        no_case_endpoint_regression=all(r['endpoint']['dynamic']['mae_K']<=1.05*best(r['endpoint']) for r in rows),
        informative_action_cases=sum(r['action_effect_K']>=.02 for r in rows)>=2)
    result=dict(status='complete_verified',forecast_qualified=all(gates.values()),gates=gates,
        protocol_sha256=sha(OUT/'protocol.json'),cases=rows,overall=overall,occupied=occ,endpoint=endpoint,
        action_effect_error={k:metrics(np.concatenate(v)) for k,v in effect_errors.items()},
        scope=protocol['scope'],units='Kelvin prediction errors; endpoint pools3constant-action branches per case. Action-effect error is supplementary descriptive, not a changed qualification gate. Occupancy mask is global public occupancy, not room occupancy. Correlated frames are descriptive, not independent samples.')
    write(OUT/'verified_review.json',result)
    lines=['# Room dynamics forecast audit','','Scope: '+protocol['scope'],'',
        '| Predictor | One-step MAE K | Occupied MAE K | 30min endpoint MAE K |','|---|---:|---:|---:|']
    for name in ['persistence','linear','legacy','dynamic']:
        lines.append(f"| {name} | {overall[name]['mae_K']:.6f} | {occ[name]['mae_K']:.6f} | {endpoint[name]['mae_K']:.6f} |")
    lines+=['','Forecast gate passed: '+str(result['forecast_qualified']), '',json.dumps(gates,indent=2),
        '',result['units'],'','No learned-model commands were sent to the baseline trajectory. No notebook qualification.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

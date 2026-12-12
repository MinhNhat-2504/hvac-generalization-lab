"""Independent formula/coverage checks and unchanged-threshold hybrid screening."""
import json
import numpy as np
from run_round2_hybrid_forecast import OUT,OLD,REGIMES,CASES,sha,write,plan

BASELINES=('persistence','linear','legacy','dynamic','damped')


def metric(error):
    if not error.size or not np.isfinite(error).all():raise ValueError('Missing finite forecast coverage')
    return dict(mae_K=float(np.mean(abs(error))),rmse_K=float(np.sqrt(np.mean(error**2))))


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol!=json.loads(json.dumps(plan())):raise ValueError('Hybrid source/input protocol differs')
    pooled={};occupied={};endpoint={};cases=[];sources={};effects={};used=0;total=0
    for case in CASES:
        key='__'.join(case);meta=json.loads((OUT/(key+'.json')).read_text());old=json.loads((OLD/(key+'.json')).read_text())
        paths=((OUT/(key+'.npz'),'arrays_sha256'),(OLD/(key+'.npz'),'original_arrays_sha256'),(REGIMES/(key+'.npz'),'regimes_arrays_sha256'))
        for path,field in paths:
            if sha(path)!=meta[field]:raise ValueError('Evidence hash differs')
        if meta['protocol_sha256']!=sha(OUT/'protocol.json') or meta['status']!='complete':raise ValueError('Hybrid output incomplete')
        with np.load(OLD/(key+'.npz'),allow_pickle=False) as z,np.load(REGIMES/(key+'.npz'),allow_pickle=False) as r,np.load(OUT/(key+'.npz'),allow_pickle=False) as h:
            if not np.array_equal(z['index'],h['index']) or not np.array_equal(z['index'],r['index']):raise ValueError('Missing/alignment frame')
            public=z['predictions'];fan=r['fan_state'];occ=z['occupied'];point=h['hybrid']
            mask=occ[:,None] & ((fan==0)|(fan==2));expected=np.where(mask,public[:,1,:],public[:,3,:])
            if not np.array_equal(expected,point) or not np.array_equal(mask,h['simple_mask']):raise ValueError('Hybrid point formula mismatch')
            if not np.isfinite(point).all():raise ValueError('Invalid hybrid points')
            score=z['index']>=288;o=score & occ;used+=int(mask[o].sum());total+=int(mask[o].size)
            row=dict(building=case[0],weather=case[1],overall={},occupied={},endpoint={})
            predictions={name:public[:,j,:] for j,name in enumerate(BASELINES[:4])}
            predictions.update(damped=public[:,1,:],hybrid=point)
            for name,p in predictions.items():
                error=p-z['targets'];e=error[score].ravel();oe=error[o].ravel()
                pooled.setdefault(name,[]).append(e);occupied.setdefault(name,[]).append(oe)
                row['overall'][name]=metric(e);row['occupied'][name]=metric(oe)
            idx=int(np.flatnonzero(z['index']==old['branches']['index'])[0]);t=public[idx,0];trend=public[idx,1]-t
            simple=mask[idx];damped=np.array([t+sum(.5**j for j in range(horizon))*trend for horizon in range(2,8)])
            ref=np.asarray(old['branches']['trials'][0]['forecasts']['dynamic']);trial_errors={}
            for trial,result in zip(old['branches']['trials'],meta['branches']):
                if result['name']!=trial['name']:raise ValueError('Wrong action branch')
                original={k:np.asarray(v) for k,v in trial['forecasts'].items()};actual=np.asarray(trial['actual'])
                expected=np.where(simple[None,:],damped,ref)+(original['dynamic']-ref)
                if not np.allclose(result['hybrid'],expected,rtol=0,atol=1e-12) or not np.allclose(result['damped'],damped,rtol=0,atol=1e-12):raise ValueError('Trajectory formula/age mismatch')
                original.update(damped=np.asarray(result['damped']),hybrid=np.asarray(result['hybrid']))
                for name,prediction in original.items():
                    if prediction.shape!=actual.shape or not np.isfinite(prediction).all():raise ValueError('Missing counterfactual path')
                    e=prediction[-1]-actual[-1];endpoint.setdefault(name,[]).append(e);trial_errors.setdefault(name,[]).append(e)
                    if trial is not old['branches']['trials'][0]:
                        base=(np.asarray(meta['branches'][0][name]) if name in ('hybrid','damped') else np.asarray(old['branches']['trials'][0]['forecasts'][name]))
                        effect=actual[-1]-np.asarray(old['branches']['trials'][0]['actual'])[-1]
                        effects.setdefault(name,[]).append((prediction[-1]-base[-1])-effect)
            row['endpoint']={k:metric(np.concatenate(v)) for k,v in trial_errors.items()};cases.append(row)
        sources[key]={field:meta[field] for _,field in paths}
    overall={k:metric(np.concatenate(v)) for k,v in pooled.items()};occ={k:metric(np.concatenate(v)) for k,v in occupied.items()};end={k:metric(np.concatenate(v)) for k,v in endpoint.items()}
    best=lambda d:min(d[k]['mae_K'] for k in BASELINES)
    old=json.loads((OLD/'verified_review.json').read_text())
    for name in BASELINES[:4]:
        for new,oldkey in ((overall,'overall'),(occ,'occupied'),(end,'endpoint')):
            if not np.isclose(new[name]['mae_K'],old[oldkey][name]['mae_K'],atol=1e-12,rtol=0):raise ValueError('Historical comparator differs')
    gates=dict(one_step_overall=overall['hybrid']['mae_K']<=.95*best(overall),one_step_occupied=occ['hybrid']['mae_K']<=.95*best(occ),
        no_case_one_step_regression=all(r['overall']['hybrid']['mae_K']<=1.01*best(r['overall']) for r in cases),
        endpoint=end['hybrid']['mae_K']<=.95*best(end),no_case_endpoint_regression=all(r['endpoint']['hybrid']['mae_K']<=1.05*best(r['endpoint']) for r in cases),
        informative_action_cases=sum(r['action_effect_K']>=.02 for r in old['cases'])>=2)
    action={k:metric(np.concatenate(v)) for k,v in effects.items()}
    if not np.isclose(action['hybrid']['mae_K'],action['dynamic']['mae_K'],rtol=0,atol=1e-12):raise ValueError('Learned response preservation fails')
    result=dict(status='complete_verified',forecast_qualified=all(gates.values()),gates=gates,protocol_sha256=sha(OUT/'protocol.json'),sources=sources,
        overall=overall,occupied=occ,endpoint=end,action_effect_error=action,cases=cases,occupied_simple_room_steps=used,occupied_room_steps=total,
        scope=protocol['evidence']+' '+protocol['scope'])
    write(OUT/'verified_review.json',result)
    lines=['# Fixed hybrid forecast audit','',result['scope'],'',
        '| Predictor | Overall MAE K | Occupied MAE K | 30min endpoint MAE K |','|---|---:|---:|---:|']
    for name in (*BASELINES,'hybrid'):lines.append(f"| {name} | {overall[name]['mae_K']:.6f} | {occ[name]['mae_K']:.6f} | {end[name]['mae_K']:.6f} |")
    lines+=['','Forecast qualification: '+str(result['forecast_qualified']),'',json.dumps(gates,indent=2),
        '',f'Occupied simple forecast uses{used}/{total} room-steps. All action-effect contrasts are preserved; no targets enter composition.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],gates=gates,overall=overall,occupied=occ,endpoint=end),indent=2))


if __name__=='__main__':main()

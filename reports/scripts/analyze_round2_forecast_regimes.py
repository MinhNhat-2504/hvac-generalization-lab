"""Descriptive error partition; no altered forecasts, outcomes or original gates."""
import json
import numpy as np
from replay_round2_forecast_regimes import OUT,OLD,CASES,sha,write,plan
from round2_forecast_regimes import FAN_NAMES,MODE_NAMES,RegimeLabels
from round2_room_dynamics import FEATURES

MODELS=('persistence','linear','legacy','dynamic')


def summarize(errors,contributions,mask):
    n=int(mask.sum())
    if not n:return dict(count=0,models=None,excess_absolute_error_K=None,mean_contributions_K=None)
    e=errors[mask];c=contributions[mask]
    result=dict(count=n,models={},excess_absolute_error_K=float(np.sum(abs(e[:,3])-abs(e[:,1]))),
        mean_actual_increment_K=float(-e[:,0].mean()),mean_dynamic_increment_K=float(c.sum(axis=1).mean()),
        mean_contributions_K={name:float(v) for name,v in zip(FEATURES,c.mean(axis=0))},
        mean_absolute_contributions_K={name:float(v) for name,v in zip(FEATURES,np.mean(abs(c),axis=0))})
    for j,name in enumerate(MODELS):
        a=abs(e[:,j]);result['models'][name]=dict(mae_K=float(a.mean()),rmse_K=float(np.sqrt(np.mean(e[:,j]**2))),
            bias_K=float(e[:,j].mean()),median_abs_K=float(np.median(a)),p90_abs_K=float(np.quantile(a,.9)),p99_abs_K=float(np.quantile(a,.99)))
    return result


def partition(errors,contributions,fan,mode,occupied):
    result={}
    for scope,mask in (('all',np.ones(len(errors),dtype=bool)),('occupied',occupied)):
        total=summarize(errors,contributions,mask)
        result[scope]=dict(total=total,fan={},mode={},joint={})
        for i,name in enumerate(FAN_NAMES):result[scope]['fan'][name]=summarize(errors,contributions,mask & (fan==i))
        for j,name in enumerate(MODE_NAMES):result[scope]['mode'][name]=summarize(errors,contributions,mask & (mode==j))
        for i,f in enumerate(FAN_NAMES):
            for j,m in enumerate(MODE_NAMES):result[scope]['joint'][f+' / '+m]=summarize(errors,contributions,mask & (fan==i) & (mode==j))
        for dimension in ('fan','mode','joint'):
            groups=result[scope][dimension].values()
            if sum(g['count'] for g in groups)!=total['count']:raise ValueError('Labels do not partition sample population')
            excess=sum(g['excess_absolute_error_K'] or 0 for g in groups)
            if not np.isclose(excess,total['excess_absolute_error_K'],atol=1e-9,rtol=1e-12):raise ValueError('Error budget does not close')
    return result


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Diagnostic sources differ')
    all_arrays=[];cases=[];sources={}
    for case in CASES:
        key='__'.join(case);meta=json.loads((OUT/(key+'.json')).read_text())
        if meta['protocol_sha256']!=sha(OUT/'protocol.json') or meta['arrays_sha256']!=sha(OUT/(key+'.npz')) or meta['original_arrays_sha256']!=sha(OLD/(key+'.npz')):raise ValueError('Trace hash differs')
        if meta['status']!='complete_exact_replay' or not meta['exact_counterfactual_replay']:raise ValueError('Replay incomplete')
        with np.load(OLD/(key+'.npz'),allow_pickle=False) as z,np.load(OUT/(key+'.npz'),allow_pickle=False) as archive:
            # NPZ members are lazy: decompress each telemetry array once, not once per frame.
            r={name:archive[name] for name in archive.files}
            if not np.array_equal(z['index'],r['index']):raise ValueError('Misaligned trace')
            relabel=RegimeLabels()
            for frame,x in enumerate(r['features']):
                if not np.isfinite(x).all():raise ValueError('Nonfinite public inputs')
                classified=relabel.update(x)
                for j,name in enumerate(('fan_state','mode','age','supply_gap')):
                    if not np.array_equal(classified[j],r[name][frame]):raise ValueError('Stored regime labels differ from raw inputs')
            mask=z['index']>=288
            e=(z['predictions'][mask]-z['targets'][mask,None,:]).transpose(0,2,1).reshape(-1,4)
            c=r['contributions'][mask].reshape(-1,len(FEATURES));fan=r['fan_state'][mask].ravel();mode=r['mode'][mask].ravel()
            occ=np.broadcast_to(z['occupied'][mask,None],r['fan_state'][mask].shape).ravel()
            if not np.isfinite(e).all() or not np.isfinite(c).all() or not np.isin(fan,range(4)).all() or not np.isin(mode,range(5)).all():raise ValueError('Invalid trace')
            if not np.isfinite(r['features'][mask]).all():raise ValueError('Nonfinite features')
            if not np.allclose(z['predictions'][mask,3,:],z['predictions'][mask,0,:]+r['contributions'][mask].sum(axis=2),atol=1e-12,rtol=0):raise ValueError('Feature contribution closure differs')
            data=(e,c,fan,mode,occ);cases.append(dict(building=case[0],weather=case[1],errors=partition(*data)));all_arrays.append(data)
        sources[key]=dict(original_arrays_sha256=meta['original_arrays_sha256'],regime_arrays_sha256=meta['arrays_sha256'])
    joined=[np.concatenate([a[i] for a in all_arrays]) for i in range(5)];pooled=partition(*joined)
    original=json.loads((OLD/'verified_review.json').read_text())
    for name in MODELS:
        if not np.isclose(pooled['occupied']['total']['models'][name]['mae_K'],original['occupied'][name]['mae_K'],atol=1e-12,rtol=0):raise ValueError('Old pooled result changed')
    groups=pooled['occupied']['joint'];n=pooled['occupied']['total']['count']
    ranking=sorted([dict(group=k,count=g['count'],excess_absolute_error_K=g['excess_absolute_error_K'],
        contribution_to_occupied_MAE_K=g['excess_absolute_error_K']/n) for k,g in groups.items() if g['count']],key=lambda x:x['excess_absolute_error_K'],reverse=True)
    for item in ranking:
        details=[]
        for case in cases:
            g=case['errors']['occupied']['joint'][item['group']]
            if g['count']:details.append(dict(building=case['building'],weather=case['weather'],count=g['count'],
                mae_delta_K=g['models']['dynamic']['mae_K']-g['models']['linear']['mae_K']))
        item['per_case']=details
    result=dict(status='complete_verified',scope='Post-hoc descriptive partition of four exposed training prefixes, exact frozen V12 and forecast replay. Labels are public command proxies, not measured room heat flux. Correlated room-time frames; no independent causal or validation claim.',
        fixed_reference='linear',protocol_sha256=sha(OUT/'protocol.json'),analysis_source_sha256=sha(__file__),sources=sources,
        original_forecast_review_sha256=sha(OLD/'verified_review.json'),cases=cases,pooled=pooled,occupied_excess_ranking=ranking,
        limitations='Feature contributions are an algebraic model decomposition, not causal attribution. Aggregate occupancy does not reveal room occupancy. Positive excess means worse than fixedlinear; best-in-stratum comparisons are descriptive and cannot select a deployable policy.')
    write(OUT/'verified_review.json',result)
    lines=['# Forecast error by public operating regime','','All4replays match original predictions/targets and constant-action branches exactly.',
        '',result['scope'],'','Fixed comparator: linear trend, selected before partition analysis. The original qualification remains failed.','',
        '| Occupied group | Room-steps | Linear MAE K | Dynamic MAE K | Excess error sum K |','|---|---:|---:|---:|---:|']
    for item in ranking:
        name=item['group'];g=groups[name]
        lines.append(f"| {name} | {g['count']} | {g['models']['linear']['mae_K']:.6f} | {g['models']['dynamic']['mae_K']:.6f} | {g['excess_absolute_error_K']:+.4f} |")
    lines+=['',result['limitations'],'','Empty groups are retained in JSON with count0 and null metrics; no missing modes are imputed.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],occupied_total=pooled['occupied']['total'],ranked_groups=ranking),indent=2))


if __name__=='__main__':main()

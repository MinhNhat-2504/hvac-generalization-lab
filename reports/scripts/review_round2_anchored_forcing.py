"""Reuse frozen raw-target audit, add exact gain-learner ablation comparator."""
import contextlib
import io
import json
import numpy as np
import review_round2_direct_forcing as raw
from run_round2_anchored_forcing import OUT,DIRECT,CASES,sha,write,plan

OLDER=('persistence','linear','legacy','dynamic','damped','hybrid')
PRIOR=(*OLDER,'direct')


def main():
    previous=json.loads((DIRECT/'verified_review.json').read_text())
    raw.OUT=OUT;raw.plan=plan
    # Same raw targets, coverage, clock-aligned indices and metric equations.
    with contextlib.redirect_stdout(io.StringIO()):raw.main()
    result=json.loads((OUT/'verified_review.json').read_text())
    for group,metrics in result['metrics'].items():
        metrics['anchor']=metrics.pop('direct');metrics['direct']=previous['metrics'][group]['direct']
    for i,case in enumerate(CASES):
        key='__'.join(case);path=OUT/(key+'.json');d=json.loads(path.read_text())
        if not d['gain_learner_exactly_unchanged'] or d['direct_arrays_sha256']!=sha(DIRECT/(key+'.npz')):raise ValueError('Gain ablation provenance differs')
        with np.load(OUT/(key+'.npz'),allow_pickle=False) as z,np.load(DIRECT/(key+'.npz'),allow_pickle=False) as old:
            for name in ('gain','excitation','index'):
                if not np.array_equal(z[name],old[name]):raise ValueError('Gain learner changed')
        row=result['cases'][i];prior=previous['cases'][i]
        if (row['building'],row['weather'])!=case or (prior['building'],prior['weather'])!=case:raise ValueError('Comparator cohort differs')
        for group in ('overall','occupied','endpoint','background','response'):
            row[group]['anchor']=row[group].pop('direct');row[group]['direct']=prior[group]['direct']
    metrics=result['metrics'];best=lambda d,names=PRIOR:min(d[k]['mae_K'] for k in names)
    informative=sum(c['actual_action_effect_K']>=.02 for c in result['cases'])>=2
    gates=dict(one_step_overall=metrics['overall']['anchor']['mae_K']<=.95*best(metrics['overall']),
        one_step_occupied=metrics['occupied']['anchor']['mae_K']<=.95*best(metrics['occupied']),
        no_case_one_step_regression=all(c['overall']['anchor']['mae_K']<=1.01*best(c['overall']) for c in result['cases']),
        endpoint=metrics['endpoint']['anchor']['mae_K']<=.95*best(metrics['endpoint']),
        no_case_endpoint_regression=all(c['endpoint']['anchor']['mae_K']<=1.05*best(c['endpoint']) for c in result['cases']),
        informative_action_cases=informative,background=metrics['background']['anchor']['mae_K']<=.95*best(metrics['background']),
        response_gain_retained=metrics['response']['anchor']['mae_K']<=.95*best(metrics['response'],(*OLDER,'zero')),
        response_not_worse_than_direct=metrics['response']['anchor']['mae_K']<=1.01*metrics['response']['direct']['mae_K'])
    result.update(forecast_qualified=all(gates.values()),gates=gates,scope=plan()['scope']+' Commonprefixindices288..865 only. Exactly unchanged online gains; no control/notebook qualification.',
        previous_direct_review_sha256=sha(DIRECT/'verified_review.json'))
    write(OUT/'verified_review.json',result)
    lines=['# Anchored forcing paired readout audit','',result['scope'],'','| Predictor | Overall MAE K | Occupied MAE K | Reference30min MAE K | All30min MAE K | Effect MAE K |','|---|---:|---:|---:|---:|---:|']
    for name in (*PRIOR,'anchor'):
        values=' | '.join(f"{metrics[g][name]['mae_K']:.6f}" for g in ('overall','occupied','background','endpoint','response'))
        lines.append('| '+name+' | '+values+' |')
    lines+=['','Qualification: '+str(result['forecast_qualified']),'',json.dumps(gates,indent=2)]
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(dict(status=result['status'],gates=gates,metrics=metrics),indent=2))


if __name__=='__main__':main()

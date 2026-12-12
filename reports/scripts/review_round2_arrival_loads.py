"""Saved-path factorial review; signed effects, no controller efficacy claim."""
import json
import numpy as np
from run_round2_arrival_loads import OUT,CASES,ARMS,plan,sha,write
from round2_arrival_loads import contrasts


def stats(a):
    a=np.asarray(a);return dict(mean_K=float(a.mean()),min_K=float(a.min()),max_K=float(a.max()),mean_absolute_K=float(abs(a).mean()))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked source/protocol differs')
    inputs={};cases=[];pooled={h:{} for h in ('5min','30min')}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text());inputs[key]=sha(p)
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['exact_scalar_steps']!=870 or not d['sham_exact'] or not d['occupancy_rng_exact']:raise ValueError('Incomplete intervention')
        arms=d['arms'];paths={k:np.array(arms[k]['temperatures']) for k in ARMS}
        if not np.array_equal(paths['sham'],paths['control']):raise ValueError('Sham temperatures differ')
        for name in ARMS:
            a=arms[name]
            if a['public']!=arms['control']['public'] or a['heat_counts']!=arms['control']['heat_counts']:raise ValueError('Occupancy trajectory differs')
            density=d['background_density']*(d['standby_fraction'] if name in ('background_held','both_held') else 1)
            if a['background_density']!=density or a['people_heat_w']!=(0 if name in ('people_held','both_held') else d['people_heat_w']):raise ValueError('Wrong load edit')
            if paths[name].shape!=paths['control'].shape or paths[name].shape[0]!=6 or not np.isfinite(paths[name]).all():raise ValueError('Path coverage differs')
        effects=contrasts(paths);rows={}
        for h,j in (('5min',0),('30min',5)):
            rows[h]={k:stats(v[j]) for k,v in effects.items()}
            rows[h]['observed_warming']=stats(paths['control'][j]-np.array(d['initial_temperature']))
            for k,v in effects.items():pooled[h].setdefault(k,[]).append(v[j])
        extra_density=d['background_density']*(1-d['standby_fraction'])
        cases.append(dict(case=key,effects=rows,area_m2=d['area_m2'],extra_background_w=d['area_m2']*extra_density,
            people_w_by_step=[n*d['people_heat_w'] for n in arms['control']['heat_counts']],
            per_vav_effects={k:v.tolist() for k,v in effects.items()}))
    summary={h:{k:stats(np.concatenate(v)) for k,v in rows.items()} for h,rows in pooled.items()}
    review=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sha(__file__),
        inputs=inputs,cases=cases,pooled=summary,
        scope='Signed conditional effects with identical initial state/RNG/V12commands. Symmetric attribution splits interaction equally, not a physical identification or universal causal share. Exposed cases; no forecast-error-loss mediation, comfort/controller or notebook qualification.')
    write(OUT/'verified_review.json',review)
    print(json.dumps(dict(pooled=summary,cases=[dict(case=c['case'],extra_background_w=c['extra_background_w'],people_w_by_step=c['people_w_by_step'],effects=c['effects']) for c in cases]),indent=2))


if __name__=='__main__':main()

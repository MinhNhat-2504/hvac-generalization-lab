"""Audit valve isolation and frozen-head effects; never certify a controller."""
import csv
import json
import numpy as np
from run_round2_reheat_response import OUT,REPO,ROOT,CASES,BRANCHES,plan,sha,write
from round2_reheat_response import valve_branch,effect_metrics


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Locked reheat protocol differs')
    cases=[];inputs={};primary=[];informative=0;isolated=0
    for case in CASES:
        key='__'.join(case);path=OUT/(key+'.json');d=json.loads(path.read_text());inputs[key]=sha(path)
        if d['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Reheat result provenance differs')
        if d['status']=='no_public_support':cases.append(dict(case=key,status=d['status'],states=[]));continue
        if d['status']!='complete_exact_prefix' or d['exact_scalar_steps']!=882 or d['exact_prediction_frames']!=881 or not d['final_gain_exact']:raise ValueError('Incomplete native prefix')
        with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:csvrows=[[float(r[n]) for n in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
        states=[]
        for s in d['states']:
            branches=s['branches'];ref=branches[0];sham=branches[1];target=s['target'];vav=s['vav'];valve=s['valve_index']
            if tuple(b['name'] for b in branches)!=BRANCHES:raise ValueError('Branch coverage differs')
            if any(ref[n]!=sham[n] for n in ('action','prediction','actual','rows','telemetry','initial_fingerprint','initial_rng_sha256')):raise ValueError('Sham differs')
            if ref['rows'][0]!=csvrows[s['index']]:raise ValueError('First reference step differs from V12')
            a={k:np.asarray(v) for k,v in ref['action'].items()};audited=[]
            for branch in branches:
                if branch['initial_fingerprint']!=ref['initial_fingerprint'] or branch['initial_rng_sha256']!=ref['initial_rng_sha256']:raise ValueError('Common initial state/RNG differs')
                if any(row[0]!=other[0] or row[5]!=other[5] for row,other in zip(branch['rows'],ref['rows'])):raise ValueError('Time/occupancy differs')
                expected,_=valve_branch(a,valve,branch['name']);action={k:np.asarray(v) for k,v in branch['action'].items()}
                for name in a:
                    mask=np.ones(a[name].shape,dtype=bool)
                    if name=='continuous_action':mask[valve]=False
                    if not np.array_equal(a[name][mask],action[name][mask]) or not np.allclose(action[name],expected[name],atol=2e-7,rtol=0):raise ValueError('Other command changed')
                delta=(float(action['continuous_action'][valve])-float(a['continuous_action'][valve]))/2
                if abs(delta-branch['delta_fraction'])>1e-12:raise ValueError('Effective valve amplitude differs')
                for name in ('prediction','actual'):
                    if np.asarray(branch[name]).shape!=(6,len(s['gain'])) or not np.isfinite(branch[name]).all():raise ValueError('Temperature paths invalid')
                effect=effect_metrics(branch['prediction'],branch['actual'],np.asarray(ref['prediction']),np.asarray(ref['actual']),target)
                flow=[];sat=[];water=[];coil=[]
                for t,rt in zip(branch['telemetry'],ref['telemetry']):
                    if t.keys()!=rt.keys():raise ValueError('Solver telemetry coverage differs')
                    flow.append(max(abs(t[v]['flow_m3s']-rt[v]['flow_m3s']) for v in t))
                    sat.append(max(abs(t[v]['sat_K']-rt[v]['sat_K']) for v in t))
                    water.append(abs(t[vav]['entering_water_K']-rt[vav]['entering_water_K']))
                    coil.append(t[vav]['heat_W']-rt[vav]['heat_W'])
                isolation=flow[0]<=1e-12 and sat[0]<=1e-10 and water[0]<=1e-10
                audited.append(dict(name=branch['name'],delta_fraction=delta,effect=effect,
                    flow_drift_m3s=flow,sat_drift_K=sat,water_drift_K=water,target_coil_delta_W=coil,first_step_isolated=isolation,
                    first_reference_coil_W=ref['telemetry'][0][vav]['heat_W']))
            closed=audited[-1];isolated+=int(closed['first_step_isolated']);heat_active=abs(closed['target_coil_delta_W'][0])>1e-6
            informative+=int(heat_active and closed['first_step_isolated'])
            primary.append(dict(case=key,index=s['index'],vav=vav,predicted_K=closed['effect']['target_predicted_K'][0],actual_K=closed['effect']['target_actual_K'][0],error_K=closed['effect']['target_error_K'][0],isolation=closed['first_step_isolated'],coil_changed=heat_active))
            states.append(dict(index=s['index'],window=s['window'],vav=vav,target=target,gain_reheat=s['gain'][target][1],branches=audited))
        cases.append(dict(case=key,status=d['status'],states=states,unselected_windows=d['unselected_windows']))
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,cases=cases,
        primary=primary,total_states=len(primary),first_step_isolated=isolated,informative_states=informative,
        primary_target_effect_mae_K=float(np.mean([abs(r['error_K']) for r in primary])) if primary else None,
        scope='Conditional reheat-actuator response from exposed V12 states, not physical gain fitting or controller efficacy. Full closure is primary, +/-10pp are fixed saturation diagnostics. Firststepactualflow/SAT/water isolation checked; laterthermal/mixedair/boiler feedback reported. No failure or zero-support state excluded, no gate/parameter/controller/notebook change.')
    write(OUT/'verified_review.json',result);print(json.dumps(dict(primary=primary,total_states=len(primary),first_step_isolated=isolated,informative_states=informative),indent=2))


if __name__=='__main__':main()

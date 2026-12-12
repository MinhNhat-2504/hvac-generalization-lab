"""Independent coverage, common-state, delivery and valve-response audit."""
import csv
import json
import numpy as np
from run_round2_reheat_cohort import OUT,ROOT,REPO,sha,write,verify_plan
from round2_reheat_ladder import BRANCHES,WINDOWS,candidate_window,select_region,ladder_action


def main():
    plan=verify_plan();cases=[];states=[];hashes={};native_steps=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=json.loads(path.read_text());hashes[key]=sha(path)
        if d['status']!='complete_exact_prefix' or d['protocol_sha256']!=sha(OUT/'protocol.json') or d['steps']!=882 or len(d['public_prefix'])!=882:raise ValueError('Incomplete case')
        native_steps+=882;vavs=d['vavs'];n=len(vavs);prefix=d['public_prefix'];found={}
        for k,row in enumerate(prefix):
            if row['index']!=k or np.shape(row['raw'])!=(n,5) or not np.isfinite(row['raw']).all():raise ValueError('Invalid public input coverage')
            if k and row['received_temperature_K']!=prefix[k-1]['next_received_temperature_K']:raise ValueError('Public observation chain broken')
            windows=candidate_window(k,row['headcount']);target=select_region(row['raw'],bool(row['pump_on']),vavs)
            for window in windows:
                if window not in found and target is not None:found[window]=(k,target)
        missing=[label for label,_,_ in WINDOWS if label not in found]
        if d['unselected_windows']!=missing or len(d['states'])!=len(found):raise ValueError('Missing support not retained')
        scalar=ROOT/'results/training'/(key+'__V12.csv')
        if sha(scalar)!=item['scalar_sha256']:raise ValueError('Reference CSV differs')
        with scalar.open() as f:csvrows=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
        for state in d['states']:
            index=state['index'];target=state['target'];vav=state['vav'];valve=state['valve_index'];branches=state['branches']
            if found[state['window']]!=(index,target) or vavs[target]!=vav:raise ValueError('Post-outcome checkpoint selection differs')
            if tuple(b['name'] for b in branches)!=BRANCHES:raise ValueError('Incomplete ladder')
            ref=branches[0];sham=branches[1]
            for field in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry','initial_fingerprint','initial_rng_sha256'):
                if ref[field]!=sham[field]:raise ValueError('Sham mismatch')
            if ref['rows'][0]!=csvrows[index]:raise ValueError('First reference row mismatch')
            reference={k:np.array(v) for k,v in ref['action'].items()};reference_physical=np.array(ref['private_physical_temperature_K']);reference_public=np.array(ref['public_received_temperature_K'])
            audited=[]
            for branch in branches:
                if branch['initial_fingerprint']!=ref['initial_fingerprint'] or branch['initial_rng_sha256']!=ref['initial_rng_sha256']:raise ValueError('Initial snapshot/RNG mismatch')
                expected,_,_=ladder_action(reference,valve,branch['name']);action={k:np.array(v) for k,v in branch['action'].items()}
                for key_action in reference:
                    if not np.allclose(action[key_action],expected[key_action],atol=6e-8,rtol=0):raise ValueError('Intervention differs')
                    mask=np.ones(reference[key_action].shape,dtype=bool)
                    if key_action=='continuous_action':mask[valve]=False
                    if not np.array_equal(action[key_action][mask],reference[key_action][mask]):raise ValueError('Nontarget action differs')
                physical=np.array(branch['private_physical_temperature_K']);public=np.array(branch['public_received_temperature_K'])
                if physical.shape!=(7,n) or public.shape!=(7,n) or not np.isfinite(physical).all() or not np.isfinite(public).all():raise ValueError('Invalid branch trajectory')
                if any(row[0]!=rr[0] or row[5]!=rr[5] for row,rr in zip(branch['rows'],ref['rows'])):raise ValueError('Branch clock or occupancy differs')
                truth=physical-reference_physical;seen=public-reference_public
                if np.max(abs(seen[0]))>1e-10:raise ValueError('First returned aged observation changed')
                flow=[];sat=[];water=[];coil=[];delivery=[]
                for telemetry,rt in zip(branch['private_telemetry'],ref['private_telemetry']):
                    if telemetry.keys()!=rt.keys():raise ValueError('Missing solver telemetry')
                    flow.append(max(abs(telemetry[v]['flow_m3s']-rt[v]['flow_m3s']) for v in telemetry))
                    sat.append(max(abs(telemetry[v]['sat_K']-rt[v]['sat_K']) for v in telemetry))
                    water.append(abs(telemetry[vav]['entering_water_K']-rt[vav]['entering_water_K']))
                    coil.append(telemetry[vav]['heat_W']-rt[vav]['heat_W'])
                    delivery.append(abs(telemetry[vav]['valve_fraction']-branch['valve_fraction']))
                if max(delivery)>1e-7:raise ValueError('Valve command not delivered')
                isolated=flow[0]<=1e-12 and sat[0]<=1e-10 and water[0]<=1e-10
                audited.append(dict(name=branch['name'],valve_fraction=branch['valve_fraction'],delta_fraction=branch['delta_fraction'],
                    physical_effect_K=truth[:6,target].tolist(),delayed_public_effect_K=seen[1:7,target].tolist(),
                    delayed_public_vs_physical_max_gap_K=float(np.max(abs(seen[1:7]-truth[:6]))),
                    first_step_isolated=bool(isolated),flow_drift_m3s=flow,sat_drift_K=sat,water_drift_K=water,target_coil_delta_W=coil,
                    nontarget_first_effect_max_K=float(np.max(abs(np.delete(truth[0],target))))))
            ladder=[b for b in audited if b['name'].startswith('valve_')];temperatures=[b['physical_effect_K'][0] for b in ladder];heats=[b['target_coil_delta_W'][0] for b in ladder]
            close=next(b for b in audited if b['name']=='valve_0')
            flat=[dict(left=ladder[i]['valve_fraction'],right=ladder[i+1]['valve_fraction']) for i in range(len(ladder)-1) if abs(heats[i+1]-heats[i])<=1e-6 and abs(temperatures[i+1]-temperatures[i])<=1e-10]
            result=dict(case=key,building=item['building'],climate=item['weather'].split('_')[0],window=state['window'],index=index,vav=vav,
                reference_coil_W=ref['private_telemetry'][0][vav]['heat_W'],closure_effect_5min_K=close['physical_effect_K'][0],closure_coil_delta_W=close['target_coil_delta_W'][0],
                closure_isolated=close['first_step_isolated'],closure_informative=bool(close['first_step_isolated'] and abs(close['target_coil_delta_W'][0])>1e-6),
                valve_temperature_monotone=bool(np.all(np.diff(temperatures)>=-1e-9)),coil_monotone=bool(np.all(np.diff(heats)>=-1e-6)),flat_adjacent_segments=flat,branches=audited)
            states.append(result)
        cases.append(dict(case=key,building=item['building'],climate=item['weather'].split('_')[0],states=len(d['states']),absent_windows=missing))
    summary=dict(cases=len(cases),buildings=len(set(c['building'] for c in cases)),possible_checkpoints=2*len(cases),selected_checkpoints=len(states),
        informative_closure=sum(s['closure_informative'] for s in states),isolated_closure=sum(s['closure_isolated'] for s in states),
        monotone_temperature_states=sum(s['valve_temperature_monotone'] for s in states),states_with_flat_ladder=sum(bool(s['flat_adjacent_segments']) for s in states),
        native_prefix_steps=native_steps,branch_steps=len(states)*8*7,closure_5min_range_K=[min(s['closure_effect_5min_K'] for s in states),max(s['closure_effect_5min_K'] for s in states)] if states else None)
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=hashes,summary=summary,cases=cases,states=states,
        checks=dict(public_selection_reconstructed=True,all_missing_support_retained=True,same_initial_state_and_RNG=True,reference_first_step_and_sham_exact=True,only_target_valve_changed=True,valve_delivery_verified=True,public_observation_chain=True),
        scope='Expanded exposed-training actuator dataset, not unseen-building confirmation, causal attribution of later feedback, controller fit or Kaggle/comfort improvement. Physical telemetry reserved for diagnostics; public features and delayed public labels separate. Nonisolated/zero-effect states retained.'))
    print('EXPANDED_REHEAT_COHORT_COMPLETE_VERIFIED',json.dumps(summary),flush=True)


if __name__=='__main__':main()

"""Conditional SAT/flow command-path experiment, not a deployable policy.

Replays saved future command paths from one common physical state. Non-SAT,
non-flow controls stay on the control path in the factorial. A full treatment
anchor measures the remaining-control discrepancy. Never edits plant state.
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
SOURCE=REPO/'experiments/round2/analysis/hot_room_flow'
OUT=REPO/'experiments/round2/analysis/sat_flow_paths'
ARMS=('control','sham','sat_path','flow_path','sat_flow_paths','treatment_anchor')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def mix_action(control,treatment,sat_indices,flow_indices,sat=False,flow=False):
    """Pure command substitution; all unselected components stay control."""
    if set(sat_indices)&set(flow_indices):raise ValueError('Overlapping command blocks')
    if set(control)!=set(treatment):raise ValueError('Action fields differ')
    if any(len(control[k])!=len(treatment[k]) for k in control):raise ValueError('Action dimensions differ')
    out=copy.deepcopy(control)
    for indices,active in ((sat_indices,sat),(flow_indices,flow)):
        for i in indices:
            if not 0<=i<len(out['continuous_action']):raise ValueError('Invalid command index')
            if active:out['continuous_action'][i]=treatment['continuous_action'][i]
    return out


def factorial_effects(arms,field='comfort'):
    baseline=arms['control'][field]
    sat=arms['sat_path'][field]-baseline;flow=arms['flow_path'][field]-baseline
    interaction=arms['sat_flow_paths'][field]-baseline-sat-flow
    remaining=arms['treatment_anchor'][field]-arms['sat_flow_paths'][field]
    total=arms['treatment_anchor'][field]-baseline
    if not math.isclose(sat+flow+interaction+remaining,total,abs_tol=1e-12):raise ValueError('Contrast closure failed')
    return dict(sat_path_delta=sat,flow_path_delta=flow,interaction=interaction,remaining_controls_delta=remaining,total_delta=total)


def worker(index,smoke):
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    import numpy as np
    from numba import njit,_helperlib
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import constants
    import run_round2_hot_room_flow as base
    from diagnose_round2_delivered_flow import comfort_sides
    plan=json.loads((OUT/'protocol.json').read_text());case=plan['cases'][index]
    source=SOURCE/('smoke.json' if smoke else case['weather']+'__'+case['day']+'.json')
    saved=json.loads(source.read_text());case=saved['case']
    base.load_module('path_frozen_runner',ROOT/'run_round2_baselines.py').check(ROOT)
    if base.make_plan()!=json.loads((SOURCE/'protocol.json').read_text()):raise ValueError('Original protocol/source changed')
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    config=ROOT/'smart_buildings/training_scenarios/building_train_8'/case['weather']/'config.gin'
    env=ev.load_hybrid_environment(config);meta=ev.create_building_meta_data(env,config.parent);spec=env.action_spec()
    module=base.load_module('path_policy',ROOT/'policies/V12.py');p=module.FinalPolicy(meta,spec);obs,_=env.reset()
    def digest(x):
        x=np.ascontiguousarray(x);return hashlib.sha256(str(x.shape).encode()+str(x.dtype).encode()+x.tobytes()).hexdigest()
    def step(e,action):
        action=ev.validate_action(action,spec)
        for k,v in action.items():
            if not np.isfinite(v).all() or np.any(v<spec[k].low) or np.any(v>spec[k].high):raise ValueError('Invalid action')
        o,reward,end,trunc,_=e.step(action)
        if end or trunc:raise ValueError('Unexpected end')
        info,response=e.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),.2*float(response.normalized_carbon_emission),float(response.total_occupancy)]
        if not all(math.isfinite(v) for v in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Reward invalid')
        return o,row,action,info
    with (ROOT/'results/training'/f'building_train_8__{case["weather"]}__V12.csv').open() as f:
        original=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    for i in range(case['warmup']):
        obs,row,_,_=step(env,p.get_action(obs))
        if row!=original[i]:raise ValueError('Warmup differs')
        if (i+1)%576==0:print('WARMUP',i+1,'/',case['warmup'],flush=True)
    sat_indices=[c['temp_idx'] for c in p.ahu_controllers]
    flow_indices=sorted(set([c['pressure_idx'] for c in p.ahu_controllers]+[a['supply_air_damper_percentage_command'] for c in p.ahu_controllers for _,_,a in c['zones']]))
    ctrl=saved['arms']['control'];treated=saved['arms']['occupied_hot']
    paths={name:[] for name in ARMS};outside=[];first_sat=None
    for i,(cf,tf) in enumerate(zip(ctrl['fingerprints'],treated['fingerprints'])):
        c,t=cf['action'],tf['action']
        paths['control'].append(copy.deepcopy(c));paths['sham'].append(mix_action(c,t,sat_indices,flow_indices))
        paths['sat_path'].append(mix_action(c,t,sat_indices,flow_indices,sat=True))
        paths['flow_path'].append(mix_action(c,t,sat_indices,flow_indices,flow=True))
        paths['sat_flow_paths'].append(mix_action(c,t,sat_indices,flow_indices,sat=True,flow=True))
        paths['treatment_anchor'].append(copy.deepcopy(t))
        if first_sat is None and any(c['continuous_action'][j]!=t['continuous_action'][j] for j in sat_indices):first_sat=i
        if paths['sat_flow_paths'][-1]!=t:outside.append(i)
    saved_rng=copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    factor=env.building.simulator._solver._factorization;simtype=type(env.building.simulator);fd=simtype.finite_differences_timestep;physics={}
    def solve(self,*a,**k):
        physics.clear();physics.update({vid:(float(g)/(constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY),float(t)) for vid,g,t in zip(self._coupled_vavs,k['air_side_conductance'],k['supply_temperature'])})
        return fd(self,*a,**k)
    simtype.finite_differences_timestep=solve
    results={}
    try:
        for name in ARMS:
            e,o=copy.deepcopy((env,obs),{id(factor):factor} if factor is not None else {})
            if np.shares_memory(e.building.simulator.building.temp,env.building.simulator.building.temp):raise ValueError('Plant arrays shared')
            random.setstate(saved_rng[0]);np.random.set_state(saved_rng[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(saved_rng[2]))
            rows=[];fingerprints=[];telemetry=[];sim=e.building.simulator;b=sim.hvac.hot_water_system._heat_source
            for i,command in enumerate(paths[name]):
                action={k:np.asarray(v,dtype=spec[k].dtype) for k,v in command.items()}
                o,row,action,info=step(e,action);rows.append(row)
                fingerprints.append(dict(action={k:v.tolist() for k,v in action.items()},observation=digest(o),grid=digest(sim.building.temp),mass=digest(sim._solver._mass_temp),tank=float(b._current_temperature),return_water=float(b._return_water_temperature_sensor)))
                dt=(info.end_timestamp.seconds-info.start_timestamp.seconds)+(info.end_timestamp.nanos-info.start_timestamp.nanos)/1e9
                sides,rooms=comfort_sides(info.zone_reward_infos,e.reward_function,dt)
                if not math.isclose(sum(sides.values()),row[2],abs_tol=1e-8):raise ValueError('Loss split failed')
                telemetry.append(dict(sides=sides,rooms=rooms,solver_air={v:dict(flow_m3s=q,supply_K=t) for v,(q,t) in physics.items()}))
            anchor=ctrl if name in ('control','sham') else treated if name=='treatment_anchor' else None
            if anchor is not None and (rows!=anchor['rows'] or fingerprints!=anchor['fingerprints']):raise ValueError('Saved anchor replay differs: '+name)
            m=range(0 if smoke else 144,case['steps'])
            results[name]=dict(rows=rows,fingerprints=fingerprints,telemetry=telemetry,comfort=st.mean(rows[i][2] for i in m),
                cold=st.mean(telemetry[i]['sides']['cold'] for i in m),hot=st.mean(telemetry[i]['sides']['hot'] for i in m),loss=st.mean(-r[1] for r in rows))
            del e,o;gc.collect();print('PATH_COMPLETE',name,flush=True)
    finally:simtype.finite_differences_timestep=fd
    if not outside:
        for f in ('rows','fingerprints'):
            if results['sat_flow_paths'][f]!=results['treatment_anchor'][f]:raise ValueError('Complete command partition not exact')
    write(OUT/('smoke.json' if smoke else case['weather']+'__'+case['day']+'.json'),dict(status='complete_verified',case=case,source_sha256=sha(source),protocol_sha256=sha(OUT/'protocol.json'),
        sat_indices=sat_indices,flow_indices=flow_indices,remaining_control_different_steps=outside,first_sat_command_difference_step=first_sat,
        arms=results,effects={key:factorial_effects(results,key) for key in ('comfort','cold','hot','loss')}))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    original=json.loads((SOURCE/'protocol.json').read_text())
    definition=dict(cases=original['cases'],source_protocol_sha256=sha(SOURCE/'protocol.json'),source_review_sha256=sha(SOURCE/'verified_review.json'),
        source_sha256=sha(__file__),helper_sha256=sha(REPO/'reports/scripts/diagnose_round2_delivered_flow.py'),treatment='occupied_hot only; fixed before replay',
        scope='Conditional future command-path substitutions, not deployable control, natural mediation, or independent generalization. SAT factor is command, not actual air temperature. Flow factor is pressure/damper path, not constant delivered airflow. Other control paths remain V12; full-treatment anchor exposes remaining differences.',
        budget='One worker; smoke864history+6x48steps, main4dates V12history+6x168steps. No parameter search or automatic notebook export.')
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=definition:raise ValueError('Locked protocol changed')
    if not lock.exists():write(lock,definition)
    if args.worker is not None:worker(args.worker,args.smoke);return
    if not args.smoke and not (OUT/'smoke.json').exists():raise ValueError('Smoke required')
    cases=[None] if args.smoke else definition['cases']
    for i,case in enumerate(cases):
        dest=OUT/('smoke.json' if args.smoke else case['weather']+'__'+case['day']+'.json')
        if dest.exists():
            d=json.loads(dest.read_text())
            if d['protocol_sha256']!=sha(lock) or d['status']!='complete_verified':raise ValueError('Cached result differs')
            continue
        write(OUT/'status.json',dict(status='running',stage='smoke' if args.smoke else 'main',completed=i,total=len(cases),case=case,updated_at=time.time()))
        with (OUT/('smoke.log' if args.smoke else str(i)+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(i)]+(['--smoke'] if args.smoke else []),stdout=log,stderr=subprocess.STDOUT,check=True)
    write(OUT/'status.json',dict(status='complete_verified',stage='smoke' if args.smoke else 'main',completed=len(cases),total=len(cases),updated_at=time.time()))


if __name__=='__main__':main()

"""Common-state 2x2 load intervention at comfort onset; identical V12 commands."""
import argparse
import copy
import csv
import gc
import json
import os
import pickle
import random
import subprocess
import sys
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write,load_module

OUT=REPO/'experiments/round2/analysis/arrival_loads'
TIMING=REPO/'experiments/round2/analysis/channel_timing'
ARMS=('control','sham','background_held','people_held','both_held')


def plan():
    return dict(cases=CASES,checkpoint=864,steps=6,seed=20261202,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_arrival_loads.py','test_round2_arrival_loads.py','run_round2_arrival_loads.py','review_round2_arrival_loads.py')},
        manifest_sha256=sha(ROOT/'manifest.json'),timing_inputs={('__'.join(c)):sha(TIMING/('__'.join(c)+'.json')) for c in CASES},
        interventions='Four arms, identical initial grid/mass/boiler/occupancy/RNG. Control normal; backgroundheld sets uniform heat density to prior standby level without changing comfort schedule; peopleheld sets sensibleheat coefficient0 with occupancy object/counts/reward unchanged; bothheld combines. Prior public/physical occupancy must be0. Sham clone exact control.',
        commands='Control executes unchanged V12 for6steps; other4arms replay exact control command sequence. No per-arm policy feedback. Only simulator load parameters edited in memory, frozen source/files unchanged. Occupancy counts and RNG must match control after every step.',
        checks='864warmup scalar rows plus6control rows exactly match frozenCSV. Control physical path equals saved timing trace. Allsham temperatures/rows/RNG exactly match. Initial grids/mass/boiler bitwise same and unshared. No extra occupancy sampling. Clock at864 is06:00, comfort true with standby preceding05:55.',
        outcomes='Save VAV-area-weighted physical T paths. Fixed5min and30min signed conditional effects, interaction A-B-C+D, symmetrichalfinteraction allocation with exact closure. Record commanded loadW and area. Do not infer comfort/controller gains or claim attribution of forecast-error loss.',
        scope='Four repeatedly exposed cases in two buildings. Unrealizable source intervention for mechanism diagnosis; no deployable controller or notebook, no independent inference.')


def worker(index):
    import numpy as np
    from numba import njit,_helperlib
    from round2_room_dynamics import PublicRoomFeatures
    from round2_arrival_loads import hold_loads
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    load_module('load_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(s):
        random.setstate(s[0]);np.random.set_state(s[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(s[2]))
    def signature(s):return pickle.dumps(s,protocol=4)
    building,weather=CASES[index];key='__'.join(CASES[index]);folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    policy=load_module('load_V12',ROOT/'policies/V12.py').FinalPolicy(meta,spec);extract=PublicRoomFeatures(policy)
    obs,_=env.reset()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        original=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    def advance(e,a):
        o,reward,end,trunc,_=e.step(ev.validate_action(copy.deepcopy(a),spec))
        if end or trunc:raise ValueError('Unexpected end')
        info,r=e.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        return o,row
    def physical(e):
        s=e.building.simulator;temps=s.building.get_zone_average_temps();rooms=s.building.room_dict;values=[]
        for vid,_,_,_ in extract.zones:
            zs=[z for z in s.hvac.get_zones_for_vav(vid) if z in temps]
            values.append(sum(temps[z]*len(rooms[z]) for z in zs)/sum(len(rooms[z]) for z in zs))
        return np.asarray(values)
    for i in range(864):
        obs,row=advance(env,policy.get_action(obs))
        if row!=original[i]:raise ValueError('Warmup scalar changed')
        if (i+1)%288==0:print('LOAD_HEARTBEAT',key,i+1,'/864',flush=True)
    sim=env.building.simulator
    if float(obs[policy.occupancy_idx])!=0 or original[862][5]!=0:raise ValueError('Expected zero pre-arrival occupancy')
    if sim.current_timestamp.hour!=6 or sim.current_timestamp.minute!=0 or not env.building.is_comfort_mode(sim.current_timestamp):raise ValueError('Not comfort onset')
    import pandas as pd
    if env.building.is_comfort_mode(sim.current_timestamp-pd.Timedelta(minutes=5)):raise ValueError('Comfort already active')
    area=sum(len(coords) for z,coords in sim.building.room_dict.items() if z not in ('interior_wall','exterior_space'))*(sim.building.cv_size_cm/100.)**2
    initial=physical(env);snapshot=rng();factor=sim._solver._factorization
    source=[sim.building.temp.copy(),sim._solver._mass_temp.copy(),np.array([sim.hvac.hot_water_system.supply_water_temperature_sensor])]
    results={};commands=[];rngs=[]
    timing=json.loads((TIMING/(key+'.json')).read_text());targets={f['index']:f for f in timing['frames']}
    for arm in ARMS:
        e=copy.deepcopy(env,{id(factor):factor} if factor is not None else {});s=e.building.simulator
        state=[s.building.temp,s._solver._mass_temp,np.array([s.hvac.hot_water_system.supply_water_temperature_sensor])]
        if not all(np.array_equal(a,b) for a,b in zip(source,state)) or np.shares_memory(s.building.temp,sim.building.temp):raise ValueError('Branch initial states differ/share')
        hold_loads(s,background=arm in ('background_held','both_held'),people=arm in ('people_held','both_held'))
        restore(snapshot);o=obs.copy();p=copy.deepcopy(policy);path=[];rows=[];public=[];heat_counts=[]
        for j in range(6):
            if arm=='control':commands.append(ev.validate_action(p.get_action(o),spec))
            # Cache was filled by the preceding reward. Copying it is not sampling.
            occ=s._occupancy
            cache_key=occ._occupancy_cache_key
            if str(cache_key[0])!=str(s.current_timestamp):raise ValueError('Missing precomputed occupancy interval')
            heat_counts.append(float(sum(occ._occupancy_cache.values())))
            o,row=advance(e,commands[j]);path.append(physical(e));rows.append(row);public.append(float(o[policy.occupancy_idx]))
            if arm=='control':
                if row!=original[864+j] or not np.array_equal(path[-1],np.array(targets[864+j]['physical_after'])):raise ValueError('Control differs from old trajectory')
                rngs.append(signature(rng()))
            else:
                if signature(rng())!=rngs[j] or row[0]!=results['control']['rows'][j][0] or row[5]!=results['control']['rows'][j][5] or public[-1]!=results['control']['public'][j]:raise ValueError('Occupancy/RNG/clock changed')
        if arm=='sham' and (not np.array_equal(path,results['control']['temperatures']) or rows!=results['control']['rows']):raise ValueError('Sham differs')
        results[arm]=dict(temperatures=np.asarray(path).tolist(),rows=rows,public=public,heat_counts=heat_counts,
            background_density=s._internal_gain_w_per_m2,standby_fraction=s._internal_gain_standby_fraction,people_heat_w=s._occupant_sensible_heat_w)
        del e,p;gc.collect();print('LOAD_ARM_COMPLETE',key,arm,flush=True)
    restore(snapshot)
    write(OUT/(key+'.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),
        initial_temperature=initial.tolist(),area_m2=area,background_density=sim._internal_gain_w_per_m2,
        standby_fraction=sim._internal_gain_standby_fraction,people_heat_w=sim._occupant_sensible_heat_w,
        exact_scalar_steps=870,sham_exact=True,occupancy_rng_exact=True,arms=results,
        commands=[{k:v.tolist() for k,v in a.items()} for a in commands]))
    print('ARRIVAL_LOADS_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked load protocol/source changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);result=OUT/(key+'.json')
        if result.exists():
            if json.loads(result.read_text())['protocol_sha256']!=sha(path):raise ValueError('Stale load branch')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Arrival load branch failed: '+key)
    print('ALL_ARRIVAL_LOADS_COMPLETE',flush=True)


if __name__=='__main__':main()

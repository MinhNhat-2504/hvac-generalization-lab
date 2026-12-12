"""Frozen-budget public-input forecast audit; never changes V12 control."""
import argparse
import copy
import csv
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from run_round2_joint_cooling import REPO,ROOT,sha,write,load_module

OUT=REPO/'experiments/round2/analysis/room_dynamics'
CASES=[('building_train_8','phoenix_4'),('building_train_8','denver_6'),
       ('building_train_1','phoenix_5'),('building_train_1','denver_7')]
SOURCES=['round2_room_dynamics.py','run_round2_room_dynamics.py','paper_predictive_baseline.py']


def plan():
    return dict(cases=CASES,steps=2016,burnin=288,seed=20261202,
        manifest_sha256=sha(ROOT/'manifest.json'),
        sources={name:sha(REPO/'reports/scripts'/name) for name in SOURCES},
        model='11-feature per-VAV online ARX; ridge10, forgetting.999; fast/slow EWMA .05/.005; positive thermal-input signs; trend coefficient[-.95,.95]. No fitted private states.',
        comparators=['persistence','linear received trend','unchanged six-feature legacy online model, disabled supervisor on V12'],
        timing='Learn only next received T; use previous command for aged sensor. Forecast7 propagations: previous command then6 constant candidate steps; compare last6 against physical post-step VAV-area-weighted T.',
        branches='First originally occupied index>=864 per scenario. Three commands: currentV12 constant, SAT1Kcolder, nativepressure+10%; only running AHUs. No future disturbance oracle. Snapshot identical plant and RNG; no learning on branches.',
        primary_gate='Both pooled overall and globally-occupied one-step MAE >=5% lower than best comparator; each case overall <=1% regression versus its best comparator. Six-step endpoint MAE >=5% lower than best comparator; each case endpoint <=5% regression. At least2 cases have mean absolute action effect>=.02K. Full valid prediction coverage required.',
        scope='Four exposed training prefixes, two buildings, reset learning every episode. Forecast qualification only; no controller qualification, notebook, Kaggle score or independent generalization claim.')


def worker(index,smoke=False):
    import numpy as np
    from numba import njit,_helperlib
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    frozen=load_module('frozen_predictor_runner',ROOT/'run_round2_baselines.py');frozen.check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(s):
        random.setstate(s[0]);np.random.set_state(s[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(s[2]))
    building,weather=CASES[index];key=building+'__'+weather
    folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    module=load_module('forecast_V12',ROOT/'policies/V12.py')
    base=module.FinalPolicy(meta,spec);bare=module.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);model=RoomDynamics(len(extract.zones))
    obs,_=env.reset()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        original=[[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
    branch_index=96 if smoke else next(i for i,x in enumerate(original) if i>=864 and x[5]>0)
    steps=144 if smoke else 2016
    if branch_index>=steps:raise ValueError('No branch in fixed budget')
    def physical(e):
        sim=e.building.simulator;temps=sim.building.get_zone_average_temps();rooms=sim.building.room_dict
        values=[]
        for vid,_,_,_ in extract.zones:
            zones=[z for z in sim.hvac.get_zones_for_vav(vid) if z in temps]
            area=sum(len(rooms[z]) for z in zones)
            values.append(sum(temps[z]*len(rooms[z]) for z in zones)/area)
        return np.array(values)
    def advance(e,action):
        action=ev.validate_action(action,spec)
        for k,a in action.items():
            if not np.isfinite(a).all() or np.any(a<spec[k].low) or np.any(a>spec[k].high):raise ValueError('Invalid action')
        out,reward,end,trunc,_=e.step(action)
        if end or trunc:raise ValueError('Unexpected episode end')
        info,r=e.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if not np.isclose(-row[1],sum(row[2:5]),rtol=1e-5,atol=1e-10):raise ValueError('Reward closure')
        return out,row
    def branch(action,context,t,trend,previous):
        saved=rng();factor=env.building.simulator._solver._factorization
        trials=[]
        for name in ('constant_V12','colder_SAT','higher_pressure'):
            a={k:v.copy() for k,v in action.items()}
            for h,c in enumerate(base.ahu_controllers):
                if not a['discrete_action'][c['run_discrete_idx']]:continue
                if name=='colder_SAT':
                    norm=context['handlers'][h]['satnorm'];span=norm['max_native_value']-norm['min_native_value']
                    a['continuous_action'][c['temp_idx']]=np.clip(float(a['continuous_action'][c['temp_idx']])-2/span,-1,1)
                if name=='higher_pressure':
                    norm=base._pressure_norms[h];p=base.native_pressure(h,float(a['continuous_action'][c['pressure_idx']]))*1.1
                    a['continuous_action'][c['pressure_idx']]=np.clip(2*(p-norm['min_native_value'])/(norm['max_native_value']-norm['min_native_value'])-1,-1,1)
            dynamic=model.forecast(extract,context,t,trend,previous,a)
            if dynamic is None:raise ValueError('Invalid multistep forecast; no hidden clipping')
            v=t.copy();slope=trend.copy();old=[]
            for j in range(7):
                delta=legacy.model.predict(legacy.features(v,slope,obs,previous if j==0 else a));v=v+delta;slope=delta;old.append(v.copy())
            e=copy.deepcopy(env,{id(factor):factor} if factor is not None else {})
            if np.shares_memory(e.building.simulator.building.temp,env.building.simulator.building.temp):raise ValueError('Shared branch plant')
            restore(saved);actual=[]
            for j in range(6):advance(e,a);actual.append(physical(e).tolist())
            trials.append(dict(name=name,action={k:v.tolist() for k,v in a.items()},actual=actual,
                forecasts=dict(dynamic=dynamic[1:].tolist(),legacy=np.array(old)[1:].tolist(),
                    persistence=np.tile(t,(6,1)).tolist(),linear=np.array([t+(j+2)*trend for j in range(6)]).tolist())))
            del e;gc.collect()
        restore(saved);return dict(index=branch_index,trials=trials)
    frames=[];branches=None;started=time.monotonic();lagmax=0.
    for i in range(steps):
        t=extract.temperatures(obs);previous=copy.deepcopy(legacy.previous_action)
        trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature
        model.observe(t)
        action=legacy.get_action(obs);reference=bare.get_action(obs)
        if any(not np.array_equal(action[k],reference[k]) for k in action):raise ValueError('Shadow changes V12 action')
        context=extract.context(obs)
        if previous is not None:
            x=extract.features(t,trend,model.fast,model.slow,context,previous)
            forecasts=np.stack([t,t+trend,t+legacy.model.predict(legacy.features(t,trend,obs,previous)),t+model.predict(x)])
            model.queue(x,t)
        else:forecasts=None
        if i==branch_index:branches=branch(action,context,t,trend,previous)
        before=physical(env);nextobs,row=advance(env,action);target=extract.temperatures(nextobs)
        lag=float(np.max(abs(target-before)));lagmax=max(lagmax,lag)
        if lag>1e-4:raise ValueError(f'Sensor timing differs: {lag}')
        if row!=original[i]:raise ValueError(f'V12 scalar replay differs at {i}')
        if forecasts is not None:frames.append((i,forecasts,target,before,float(context['occupants'])>0))
        obs=nextobs
        if (i+1)%288==0:print('HEARTBEAT',key,i+1,'/',steps,flush=True)
    arrays=OUT/('smoke.npz' if smoke else key+'.npz')
    np.savez_compressed(arrays,index=np.array([x[0] for x in frames]),predictions=np.array([x[1] for x in frames]),
        targets=np.array([x[2] for x in frames]),physical_pre=np.array([x[3] for x in frames]),occupied=np.array([x[4] for x in frames]))
    write(arrays.with_suffix('.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),
        building=building,weather=weather,steps=steps,burnin=48 if smoke else 288,models=['persistence','linear','legacy','dynamic'],
        arrays_sha256=sha(arrays),original_csv_sha256=sha(ROOT/'results/training'/f'{key}__V12.csv'),
        exact_action_shadow_steps=steps,exact_original_scalar_steps=steps,sensor_age_max_error_K=lagmax,
        samples=model.samples,branches=branches,seconds=time.monotonic()-started,smoke=smoke))
    print('FORECAST_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json';protocol=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Locked forecast protocol/source differs')
    if not path.exists():write(path,protocol)
    if args.worker is not None:worker(args.worker,args.smoke);return
    if not args.smoke:
        d=json.loads((OUT/'smoke.json').read_text())
        if d['protocol_sha256']!=sha(path) or d['status']!='complete_verified':raise ValueError('Smoke missing')
    for i in range(1 if args.smoke else len(CASES)):
        output=OUT/('smoke.json' if args.smoke else '__'.join(CASES[i])+'.json')
        if output.exists():
            if json.loads(output.read_text())['protocol_sha256']!=sha(path):raise ValueError('Stale output')
            continue
        with (OUT/('smoke.log' if args.smoke else '__'.join(CASES[i])+'.log')).open('w') as log:
            command=[sys.executable,'-u',__file__,'--worker',str(i)]+(['--smoke'] if args.smoke else [])
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Forecast worker failed: '+str(output))
    print('FORECAST_STAGE_COMPLETE',flush=True)


if __name__=='__main__':main()

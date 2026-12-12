"""Frozen-budget public-label predictive screen, unchanged V12 actions."""
import argparse
import copy
import csv
import json
import os
import random
import subprocess
import sys
import numpy as np
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write,load_module
from round2_online_reheat import OnlineReheat,public_inputs,SHAPES

OUT=REPO/'experiments/round2/analysis/online_reheat'
OLD=REPO/'experiments/round2/analysis/channel_alignment'
STEPS=1152
NAMES=('persistence','trend','aligned_anchor','linear_reheat','saturating_reheat')


def plan():
    files=('round2_online_reheat.py','test_round2_online_reheat.py','run_round2_online_reheat.py','review_round2_online_reheat.py',
           'round2_room_dynamics.py','round2_channel_alignment.py','round2_anchored_forcing.py','round2_direct_forcing.py','paper_predictive_baseline.py')
    return dict(cases=CASES,steps=STEPS,seed=20261202,burnin=288,models=NAMES,shape_bank=SHAPES,
        sources={n:sha(REPO/'reports/scripts'/n) for n in files},manifest_sha256=sha(ROOT/'manifest.json'),
        old_inputs={'__'.join(c):sha(OLD/('__'.join(c)+'.npz')) for c in CASES},
        learner='22 hypotheses: one corrected water-side linear dose plus21 clipped shapes alpha[.003,.01,.03,.1,.3,1,3]xdischarge[303.15,308.15,313.15]K. These are source-informed hypotheses,not known device limits. Four nonnegative differenced-input gains per expert/region, ridge.1 forgetting.999; pre-update residual MSE EMA.01; predictive exponential weights temperature.01K^2. Learn only next public received T; compare exact public comfort/fan/headcount strata between successive labeled intervals. Minimum48 eligible and8 heat-dose changes>1e-5;else fallback aligned anchor. Reset every episode. No private Kv/header, reward, source config value, physical target or branch effect input.',
        timing='Previous command with previous OAT/water for aged-sensor interval; latest completed-interval public occupancy. At each origin predict before queue and next observation. Future readout uses current public weather/water and holds current command. Scale/shape scores reflect predictive association,not causal actuator identification.',
        checks='All1152 scalar rows exactly frozen V12CSV; action shadow exact; first881 oldaligned current reconstructions bitwise exact. New tails882..1151 are temporal extensions on exposed buildings,not independent buildings. All existing gates unchanged.',
        gates='Saturating primary pooled overall,occupied and occupied-reheat one-step MAE >=5% lower than best persistence/trend/aligned/linear-reheat. Each case overall<=1%, occupied<=5%,arrival864..871<=5% regression vsbest comparator. Pooled arrival<=best comparator. Sixstep endpoint overorigins864..875<=1.05*best aligned/linear. Fullfinitecoverage. Require >=1%active occupied-reheat coverage. No selection of linear arm if saturationfails. Forecast screen only,not control/notebook.',
        budget='Four1152-step native V12replays;oneCPUworker sequential. No action probes, branching, threshold retuning or new cohort claim.')


def worker(index):
    from numba import njit
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_anchored_forcing import AnchoredForcing
    from round2_channel_alignment import ChannelHistory
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    load_module('online_heat_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    building,weather=CASES[index];key='__'.join(CASES[index]);folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    mod=load_module('online_reheat_V12',ROOT/'policies/V12.py');base=mod.FinalPolicy(meta,spec);bare=mod.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);n=len(extract.zones)
    filters=RoomDynamics(n);anchor=AnchoredForcing(n);online=OnlineReheat(n);history=ChannelHistory()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        scalar=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as z:old=z['predictions'][:,4].copy()
    observations=[];points=[];paths=[];origins=[];occ=[];heating=[];ready_rows=[];spreads=[];previous_mode=None
    obs,_=env.reset()
    for i in range(STEPS):
        t=extract.temperatures(obs);observations.append(t.copy());online.observe(t,i)
        previous=copy.deepcopy(legacy.previous_action);trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature
        filters.observe(t);anchor.observe(t);action=legacy.get_action(obs);shadow=bare.get_action(obs)
        if any(not np.array_equal(action[k],shadow[k]) for k in action):raise ValueError('V12 action changed')
        context=extract.context(obs);past=history.receive(context);mode=int(float(obs[base.comfort_now_idx])>.5)
        if previous is not None:
            x=extract.features(t,trend,filters.fast,filters.slow,past,previous);b=anchor.background_features(x)
            oldpred=anchor.forecast(extract,past,t,b,previous,previous,1)[0]
            if i<=881 and not np.array_equal(oldpred,old[i-1]):raise ValueError('Old aligned forecast differs')
            u,h,raw=public_inputs(extract,past,t,previous)
            delta,spread,ready=online.predict(u,h,oldpred-t)
            predictions=np.stack([t,t+trend,oldpred,t+delta[0],t+delta[1]])
            points.append(predictions);occ.append(context['occupants']>0);heating.append((raw[:,0]>0)&(raw[:,1]>0)&(raw[:,3]>raw[:,2]))
            ready_rows.append(ready);spreads.append(spread)
            if 864<=i<=875:
                # Same frozen gain/background and held-input assumptions for
                # all three path arms; new model only changes learned response.
                trajectories=[]
                for arm in range(3):
                    v=t.copy();out=[];forcing=anchor.background(b,7)/7
                    for j in range(7):
                        ctx=past if j==0 else context;command=previous if j==0 else action
                        xx=extract.features(v,np.zeros_like(v),v,v,ctx,command)
                        fallback=forcing+np.einsum('ni,ni->n',anchor.gain,xx[:,[5,6,4,10]])
                        if arm:
                            uu,hh,_=public_inputs(extract,ctx,v,command);d,_,_=online.predict(uu,hh,fallback);increment=d[arm-1]
                        else:increment=fallback
                        v=v+increment;out.append(v.copy())
                    trajectories.append(out[1:])
                paths.append(trajectories);origins.append(i)
            # Learning inputs are public and frozen until next sensor arrives.
            fans=np.array([previous['discrete_action'][c['run_discrete_idx']] for _,_,_,c in extract.zones])
            strata=np.column_stack([np.full(n,previous_mode),fans,np.full(n,context['occupants'])])
            online.queue(t,u,h,strata,i);filters.queue(x,t);anchor.queue(x,t)
        nextobs,reward,end,trunc,_=env.step(ev.validate_action(action,spec))
        if end or trunc:raise ValueError('Unexpected end')
        info,r=env.get_reward_info_and_response();row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if row!=scalar[i]:raise ValueError('Frozen V12 scalar differs')
        obs=nextobs;previous_mode=mode
        if (i+1)%144==0:print('ONLINE_REHEAT_HEARTBEAT',key,i+1,'/',STEPS,flush=True)
    observations.append(extract.temperatures(obs));targets=np.array(observations)[2:]
    p=OUT/(key+'.npz')
    np.savez_compressed(p,index=np.arange(1,STEPS),predictions=points,targets=targets,occupied=occ,heating=heating,
        ready=ready_rows,spread_K=spreads,path_origins=origins,paths=paths,
        path_targets=np.array([[observations[i+j] for j in range(2,8)] for i in origins]),
        gain=online.gain,loss=online.loss,count=online.count,excited=online.excited)
    write(p.with_suffix('.json'),dict(status='complete_exact_replay',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(p),
        exact_scalar_steps=STEPS,old_aligned_exact_frames=881,models=NAMES,public_training_labels=online.labels))
    print('ONLINE_REHEAT_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'protocol.json';proposal=json.loads(json.dumps(plan()))
    if lock.exists() and json.loads(lock.read_text())!=proposal:raise ValueError('Frozen online reheat protocol differs')
    if not lock.exists():write(lock,proposal)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            d=json.loads(p.read_text())
            if d['protocol_sha256']!=sha(lock) or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Stale replay')
            continue
        write(OUT/'status.json',dict(status='running',case=key,completed=i,total=4))
        with (OUT/(key+'.log')).open('w') as log:r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:write(OUT/'status.json',dict(status='failed',case=key));raise RuntimeError('Online reheat worker failed '+key)
    subprocess.run([sys.executable,str(REPO/'reports/scripts/review_round2_online_reheat.py')],check=True)
    write(OUT/'status.json',dict(status='complete_verified',completed=4,total=4))


if __name__=='__main__':main()

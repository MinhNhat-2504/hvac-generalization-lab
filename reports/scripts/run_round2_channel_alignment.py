"""Paired causal current-state reconstruction and separate occupancy forecast test."""
import argparse
import copy
import csv
import json
import os
import random
import subprocess
import sys
from run_round2_room_dynamics import REPO, ROOT, CASES, sha, write, load_module

OUT=REPO/'experiments/round2/analysis/channel_alignment'
ANCHOR=REPO/'experiments/round2/analysis/anchored_forcing'
STEPS=882


def plan():
    return dict(cases=CASES,steps=STEPS,burnin=288,arrival_indices=[864,871],occupancy_origins=[864,875],
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_channel_alignment.py','test_round2_channel_alignment.py',
            'run_round2_channel_alignment.py','review_round2_channel_alignment.py','round2_anchored_forcing.py','round2_direct_forcing.py','round2_room_dynamics.py')},
        manifest_sha256=sha(ROOT/'manifest.json'),anchor_inputs={('__'.join(c)):sha(ANCHOR/('__'.join(c)+'.npz')) for c in CASES},
        reconstruction='Unchanged AnchoredForcing architecture/settings. Three arms: old current-context readout/training; aligned readout only sharing old gains; aligned training+readout. Align previous OAT/water with previous command, retain latest public completed-interval occupants and current capacity metadata. No fitted offset or new parameter search. First-frame history initializes from current context and is not scored.',
        occupancy='Separate public-only six-step prediction: fixed last3increment mean slope (four received counts), clamp predictions at0, no upper cap. Compare persistence and lastincrement linear. All arrivals864..875 fixed before outcomes; target future PUBLIC counts at t+1..t+6, only used after rollout. No future reward occupancy or per-zone/private data in forecast.',
        checks='Every scalar exactly matches V12CSV; old unaligned predictions indices1..865 exactly match frozen anchor arrays. Fullfinitecoverage. Physical temperature used only for target validation; no branch/control changes.',
        gates='Aligned-trained current-state MAE >=5% better than best persistence/linear/old anchor for both burn288..881 and arrivals864..871; each case overall <=1% and arrival <=5% regression. Report readout-only separately without selecting another winner. Occupancy fixedtrend endpoint and sixstep MAE >=5% better than best persistence/lastincrement; each case <=5% regression. No controller or 30minthermal qualification from these tests.',
        scope='Four exposed prefixes; two buildings, occupancy sequences duplicated across weather within building. Not independent confirmation. One CPU worker, no action-search.')


def worker(index):
    import numpy as np
    from numba import njit
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_anchored_forcing import AnchoredForcing
    from round2_channel_alignment import ChannelHistory,ArrivalTrend
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    load_module('aligned_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    building,weather=CASES[index];key='__'.join(CASES[index]);folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    module=load_module('aligned_V12',ROOT/'policies/V12.py');base=module.FinalPolicy(meta,spec);bare=module.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);n=len(extract.zones)
    history=ChannelHistory();arrivals=ArrivalTrend();reference=AnchoredForcing(n);aligned=AnchoredForcing(n);filters=RoomDynamics(n)
    obs,_=env.reset();frames=[];counts=[];countpred=[]
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        original=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    with np.load(ANCHOR/(key+'.npz'),allow_pickle=False) as z:old=z['predictions'].copy()
    for i in range(STEPS):
        t=extract.temperatures(obs);previous=copy.deepcopy(legacy.previous_action)
        trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature
        filters.observe(t);reference.observe(t);aligned.observe(t)
        action=legacy.get_action(obs);shadow=bare.get_action(obs)
        if any(not np.array_equal(action[k],shadow[k]) for k in action):raise ValueError('Changed V12 command')
        context=extract.context(obs);past=history.receive(context);arrivals.receive(context['occupants'])
        counts.append(context['occupants']);countpred.append(arrivals.forecast())
        if previous is not None:
            x=extract.features(t,trend,filters.fast,filters.slow,context,previous)
            xa=extract.features(t,trend,filters.fast,filters.slow,past,previous)
            predictions=np.stack([t,t+trend,
                reference.forecast(extract,context,t,reference.background_features(x),previous,previous,1)[0],
                reference.forecast(extract,past,t,reference.background_features(xa),previous,previous,1)[0],
                aligned.forecast(extract,past,t,aligned.background_features(xa),previous,previous,1)[0]])
            if i<=865 and not np.array_equal(predictions[2],old[i-1]):raise ValueError(f'Frozen anchor replay differs at {i}')
            filters.queue(x,t);reference.queue(x,t);aligned.queue(xa,t)
        nextobs,reward,end,trunc,_=env.step(ev.validate_action(action,spec))
        if end or trunc:raise ValueError('Unexpected end')
        info,r=env.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),
             .2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if row!=original[i]:raise ValueError('Scalar replay changed')
        # Next sensor y[t+1] is the current physical T[t], not a future forecast label.
        if previous is not None:frames.append((i,predictions,extract.temperatures(nextobs),context['occupants']>0))
        obs=nextobs
        if (i+1)%288==0:print('ALIGNMENT_HEARTBEAT',key,i+1,'/',STEPS,flush=True)
    arrays=OUT/(key+'.npz')
    np.savez_compressed(arrays,index=np.array([f[0] for f in frames]),predictions=np.array([f[1] for f in frames]),
        targets=np.array([f[2] for f in frames]),occupied=np.array([f[3] for f in frames]),
        public_counts=np.array(counts),occupancy_predictions=np.array(countpred),gain_original=reference.gain,gain_aligned=aligned.gain)
    write(arrays.with_suffix('.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrays),
        exact_scalar_steps=STEPS,exact_anchor_frames=865,models=['persistence','linear','anchor','readout_only','aligned'],
        occupancy_models=['persistence','last_increment','three_increment_mean'],original_csv_sha256=sha(ROOT/'results/training'/f'{key}__V12.csv')))
    print('ALIGNMENT_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked alignment study changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            d=json.loads(p.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Stale output')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Alignment replay failed: '+key)
    print('ALL_ALIGNMENT_REPLAYS_COMPLETE',flush=True)


if __name__=='__main__':main()

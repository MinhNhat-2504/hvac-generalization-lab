"""Prequential public-mode response learning; unchanged V12 and inherited gains."""
import argparse
import copy
import csv
import json
import os
import random
import subprocess
import sys
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write,load_module

OUT=REPO/'experiments/round2/analysis/schedule_forcing'
OLD=REPO/'experiments/round2/analysis/channel_alignment'
ANCHOR=REPO/'experiments/round2/analysis/anchored_forcing'
ACTIVE=REPO/'experiments/round2/analysis/hybrid_forecast/active_branches'


def plan():
    return dict(cases=CASES,steps=882,burnin=288,arrival=[864,871],checkpoint=865,seed=20261202,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_schedule_forcing.py','test_round2_schedule_forcing.py','run_round2_schedule_forcing.py','review_round2_schedule_forcing.py','round2_anchored_forcing.py','round2_direct_forcing.py','round2_room_dynamics.py')},
        manifest_sha256=sha(ROOT/'manifest.json'),
        old_inputs={('__'.join(c)):{'arrays':sha(OLD/('__'.join(c)+'.npz')),'anchor_paths':sha(ANCHOR/('__'.join(c)+'.json')),'active':sha(ACTIVE/('__'.join(c)+'.json'))} for c in CASES},
        model='One public-mode residual RLS term added to unchanged AnchoredForcing: coefficient>=0,ridge.1,forget.999,zero initial. Update only after next received T and only when realised interval-mode changes. Residual=change in observed T increment minus PRE-label inherited gains times public-input change. Inherited gain learner remains bitwise unchanged; no parameter search.',
        clock='Queue mode observed at previous decision for previous-command interval. Pending mode never replaces latest realised mode. Reconstruct currentT using previous mode; six future held-action steps use current public mode held fixed. No trueheatcoefficient, privateT, reward, fitted measuredoffset, futuremode or occupancy input.',
        budget='Four882step unchangedV12prefixes. Frozen3active sixstep branch targets reused at865; exact oldanchor path replay required. No new branchplant simulation or changedcontrol. Scores prequential; two earlier onsets may inform later exposed onset, not independent validation.',
        gates='Schedule model >=5%lower overall/occupied/arrival MAE vsbest persistence/linear/anchor/readout-only prior. <=1%percase overall and <=5%percase arrival regression. At865 >=25%lower currentstateMAE than bestprior in everycase. Allbranchendpoint >=5%better bestprior7 and <=5%percase regression. ResponseeffectMAE <=1%worse than anchor. Fullfinitecoverage; no controller/notebook qualification.',
        scope='Four reused weathercases/twobuildings. Online learned coefficients are predictive residual associations, not true identified heat gains or causal parameters.')


def worker(index):
    import numpy as np
    from numba import njit
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_schedule_forcing import ScheduleForcing
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    load_module('schedule_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    key='__'.join(CASES[index]);building,weather=CASES[index];folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    mod=load_module('schedule_V12',ROOT/'policies/V12.py');base=mod.FinalPolicy(meta,spec);bare=mod.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);filters=RoomDynamics(len(extract.zones));model=ScheduleForcing(len(extract.zones))
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as a:old={n:a[n].copy() for n in a.files}
    anchor=json.loads((ANCHOR/(key+'.json')).read_text());active=json.loads((ACTIVE/(key+'.json')).read_text())
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:original=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    obs,_=env.reset();frames=[];last_mode=None;branches=[];checkpoint=None
    for i in range(882):
        t=extract.temperatures(obs);previous=copy.deepcopy(legacy.previous_action)
        trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature
        filters.observe(t);model.observe(t)
        mode=int(float(obs[base.comfort_now_idx])>.5);age_mode=mode if last_mode is None else last_mode
        action=legacy.get_action(obs);shadow=bare.get_action(obs)
        if any(not np.array_equal(action[k],shadow[k]) for k in action):raise ValueError('V12 action differs')
        context=extract.context(obs)
        if previous is not None:
            x=extract.features(t,trend,filters.fast,filters.slow,context,previous);b=model.base.background_features(x)
            p=model.forecast(extract,context,t,b,previous,previous,1,age_mode,mode)[0]
            oldp=model.forecast(extract,context,t,b,previous,previous,1,age_mode,mode,False)[0]
            if not np.array_equal(oldp,old['predictions'][i-1,2]):raise ValueError('Disabled readout changed')
            filters.queue(x,t);model.queue(x,t,age_mode)
            if i==865:
                checkpoint=dict(events=model.events,coefficient=model.coefficient.tolist(),realised_mode=model.realised_mode,pending_mode=model.pending_mode,current_public_mode=mode)
                for j,trial in enumerate(active['trials']):
                    a={k:np.array(v) for k,v in trial['action'].items()}
                    oldpath=model.forecast(extract,context,t,b,previous,a,7,age_mode,mode,False)[1:]
                    if not np.array_equal(oldpath,np.array(anchor['paths'][j])):raise ValueError('Old frozen path differs')
                    path=model.forecast(extract,context,t,b,previous,a,7,age_mode,mode)[1:]
                    branches.append(dict(name=trial['name'],forecast=path.tolist()))
        nextobs,reward,end,trunc,_=env.step(ev.validate_action(action,spec))
        if end or trunc:raise ValueError('Unexpected end')
        info,r=env.get_reward_info_and_response();row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if row!=original[i]:raise ValueError('Scalar replay differs')
        if previous is not None:
            target=extract.temperatures(nextobs)
            if not np.array_equal(target,old['targets'][i-1]):raise ValueError('Target replay differs')
            frames.append((i,p,target,context['occupants']>0,mode,age_mode,model.events,model.coefficient.copy()))
        obs=nextobs;last_mode=mode
        if (i+1)%288==0:print('SCHEDULE_HEARTBEAT',key,i+1,'/882',flush=True)
    if not np.array_equal(model.base.gain,old['gain_original']):raise ValueError('Inherited gain learner changed')
    arrays=OUT/(key+'.npz');np.savez_compressed(arrays,index=np.array([f[0] for f in frames]),predictions=np.array([f[1] for f in frames]),
        targets=np.array([f[2] for f in frames]),occupied=np.array([f[3] for f in frames]),mode=np.array([f[4] for f in frames]),
        age_mode=np.array([f[5] for f in frames]),events=np.array([f[6] for f in frames]),coefficient=np.array([f[7] for f in frames]))
    write(arrays.with_suffix('.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrays),
        exact_scalar_steps=882,exact_old_prediction_frames=881,inherited_gain_exact=True,checkpoint=checkpoint,branches=branches))
    print('SCHEDULE_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked schedule sources changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            d=json.loads(p.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Stale schedule output')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Schedule forcing failed: '+key)
    print('ALL_SCHEDULE_FORCING_COMPLETE',flush=True)


if __name__=='__main__':main()

"""Conditional 2x2x2x2 split-state interventions, not a realizable controller reset."""
import argparse
import copy
import csv
from datetime import datetime,timezone
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/split_state_branches'
PI_MEMORY=('_zone_integral','_zone_u','_water_integral')
HOLD_MEMORY=('_hold_left','_held_action')
MEMORY=PI_MEMORY+HOLD_MEMORY
BOILER=('_current_temperature','_return_water_temperature_sensor')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def make_plan():
    review_path=REPO/'experiments/round2/analysis/training_review/review.json'
    review=json.loads(review_path.read_text())
    cases=[]
    for weather,target in (('phoenix_4','2023-06-14'),('denver_6','2023-08-30')):
        case=next(x for x in review['pairs'] if x['building']=='building_train_8' and x['weather']==weather)
        control=max(x['day'] for x in case['mornings'] if not x['failed'] and x['day']<target)
        with (ROOT/'results/training'/f'building_train_8__{weather}__V10.csv').open() as f:
            rows=list(csv.DictReader(f))
        for day,kind in ((target,'failed'),(control,'preceding_nonfailed')):
            index=next(i for i,x in enumerate(rows) if float(x['occupancy'])>0 and datetime.fromtimestamp(float(x['epoch']),timezone.utc).date().isoformat()==day)
            if index<24:raise ValueError('Insufficient warmup')
            cases.append(dict(weather=weather,day=day,kind=kind,warmup=index-24,steps=48))
    return dict(cases=cases,seed=20261202,manifest_sha256=sha(ROOT/'manifest.json'),
        source_sha256=sha(__file__),review_sha256=sha(review_path),
        hypothesis='Separate air/wall temperature grid, slow thermal mass, PI state and cooling-hold state with recipient boiler unchanged.',
        selection='Post-hoc targeted failed dates June14/Phoenix and Aug30/Denver; nearest preceding nonfailed occupied date per scenario by fixed rule.',
        factors=dict(G='Full air/wall temperature grid only, V10 donor.', S='Solver mass temperatures only, V10 donor.', P='Zone integral/u and water PI integral, V10 donor.', H='Cooling hold counters and held action, V10 donor.'),
        scope='Partial simulator-truth transplant. Recipient V12 projection history, HVAC actuators/settings, observation queue, occupancy and all unlisted state retained. Not deployment, not complete causal mediation. Thermal/water interventions are not physically realizable instantaneous actions.',
        budget='One12warmup/6step16factorial+sham smoke; four cases x two history warmups + sham and16factorial48step branches. One worker. All boiler state stays recipient.',
        gates='Exact donor/recipient warmup parity against original traces; common occupancy/time; deep-copy dynamic arrays; exact duplicate no-edit fingerprint parity and untouched original continuation, before any edited branch. Same RNG restored per branch.')


def worker(case,smoke=False):
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    import numpy as np
    from numba import njit,_helperlib
    from smart_buildings import evaluate as ev
    r=load_module('frozen_state_runner',ROOT/'run_round2_baselines.py');r.check(ROOT)
    for module in (ev,):
        if not Path(module.__file__).resolve().is_relative_to(ROOT):raise ValueError('Old simulator imported')
    @njit
    def seed_numba(n):np.random.seed(n)
    def seed():random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(x):
        random.setstate(x[0]);np.random.set_state(x[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(x[2]))
    def digest_array(x):
        x=np.ascontiguousarray(x);return hashlib.sha256(str(x.shape).encode()+str(x.dtype).encode()+x.tobytes()).hexdigest()
    def state(env,p):
        sim=env.building.simulator;b=sim.hvac.hot_water_system._heat_source
        if not b.energy_balance:raise ValueError('Expected energy-balanced boiler')
        return dict(epoch=env.current_simulation_timestamp.value/1e9,
            grid=sim.building.temp.copy(),mass=sim._solver._mass_temp.copy(),
            solved=sim._solver._solved.copy(),coupling=sim._solver._mass_coupling.copy(),
            memory={k:copy.deepcopy(getattr(p,k)) for k in MEMORY},
            boiler={k:float(getattr(b,k)) for k in BOILER},
            burner=float(b._burner_heat_rate))
    def initialize(policy):
        seed()
        folder=ROOT/'smart_buildings/training_scenarios/building_train_8'/case['weather']
        env=ev.load_hybrid_environment(folder/'config.gin')
        meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
        module=load_module('branch_'+policy,ROOT/'policies'/f'{policy}.py')
        p=module.FinalPolicy(meta,spec);obs,_=env.reset();return env,p,obs,spec
    def step(env,p,obs,spec):
        action=ev.validate_action(p.get_action(obs),spec)
        for key,v in action.items():
            if not np.isfinite(v).all() or np.any(v<spec[key].low) or np.any(v>spec[key].high):raise ValueError('Invalid branch action')
        obs,reward,end,trunc,_=env.step(action)
        if end or trunc:raise ValueError('Unexpected episode end')
        info,response=env.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),
             -.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),
             .2*float(response.normalized_carbon_emission),float(response.total_occupancy)]
        if not all(math.isfinite(x) for x in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Invalid reward')
        return obs,row,action
    def original(policy):
        with (ROOT/'results/training'/f'building_train_8__{case["weather"]}__{policy}.csv').open() as f:
            return [[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
    def warm(policy):
        env,p,obs,spec=initialize(policy);reference=original(policy)
        for i in range(case['warmup']):
            obs,row,_=step(env,p,obs,spec)
            if row!=reference[i]:raise ValueError(f'{policy} warmup diverged at {i}')
            if (i+1)%576==0:print('WARMUP',policy,i+1,'/',case['warmup'],flush=True)
        return env,p,obs,spec
    donor_env,donor_p,_,_=warm('V10');donor=state(donor_env,donor_p)
    del donor_env,donor_p;gc.collect()
    env,p,obs,spec=warm('V12');recipient=state(env,p);saved=rng()
    if donor['epoch']!=recipient['epoch'] or not np.array_equal(donor['solved'],recipient['solved']) or not np.array_equal(donor['coupling'],recipient['coupling']):raise ValueError('Donor geometry/clock differs')
    factor=env.building.simulator._solver._factorization
    results={}
    branches=[('control',(0,0,0,0)),('sham',(0,0,0,0))]+[(''.join(map(str,b)),b) for b in itertools.product((0,1),repeat=4) if any(b)]
    for name,bits in branches:
        e,c,o=copy.deepcopy((env,p,obs),{id(factor):factor} if factor is not None else {})
        sim=e.building.simulator;boiler=sim.hvac.hot_water_system._heat_source
        if np.shares_memory(sim.building.temp,env.building.simulator.building.temp) or np.shares_memory(sim._solver._mass_temp,env.building.simulator._solver._mass_temp):raise ValueError('Dynamic arrays shared')
        if bits[0]:sim.building.temp[:]=donor['grid']
        if bits[1]:sim._solver._mass_temp[:]=donor['mass']
        if bits[2]:
            for k in PI_MEMORY:setattr(c,k,copy.deepcopy(donor['memory'][k]))
        if bits[3]:
            for k in HOLD_MEMORY:setattr(c,k,copy.deepcopy(donor['memory'][k]))
        check=state(e,c)
        def canonical(value):
            return json.dumps(value,sort_keys=True,default=lambda x:x.tolist())
        for keys,selected in ((PI_MEMORY,bits[2]),(HOLD_MEMORY,bits[3])):
            for key in keys:
                expected=donor['memory'][key] if selected else recipient['memory'][key]
                if canonical(check['memory'][key])!=canonical(expected):raise ValueError('Wrong memory transplant '+key)
        if not np.array_equal(check['grid'],donor['grid'] if bits[0] else recipient['grid']) or not np.array_equal(check['mass'],donor['mass'] if bits[1] else recipient['mass']):raise ValueError('Wrong thermal transplant')
        if check['boiler']!=recipient['boiler'] or check['burner']!=recipient['burner']:raise ValueError('Wrong boiler transplant')
        restore(saved);rows=[];fingerprints=[]
        for i in range(case['steps']):
            o,row,action=step(e,c,o,spec);rows.append(row)
            fingerprints.append(dict(action={k:v.tolist() for k,v in action.items()},observation=digest_array(o),
                grid=digest_array(sim.building.temp),mass=digest_array(sim._solver._mass_temp),
                tank=float(boiler._current_temperature),return_water=float(boiler._return_water_temperature_sensor)))
        if name=='control' and rows!=original('V12')[case['warmup']:case['warmup']+case['steps']]:raise ValueError('Unedited branch diverged from original continuation')
        if name=='sham' and (rows!=results['control']['rows'] or fingerprints!=results['control']['fingerprints']):raise ValueError('Sham replay failed: edits prohibited')
        if bits[2]==0 and bits[3]==0 and any(bits) and fingerprints[0]['action']!=results['control']['fingerprints'][0]['action']:raise ValueError('Private thermal/boiler state leaked into first action')
        # Fixed48step cases: first24prearrival, next24firstoccupied-window.
        morning=rows[24:] if not smoke else rows
        results[name]=dict(bits=bits,rows=rows,fingerprints=fingerprints,
                           comfort=mean([x[2] for x in morning]),loss=mean([-x[1] for x in rows]),
                           initial_boiler_K=check['boiler'],
                           grid_change_max_K=float(np.max(np.abs(check['grid']-recipient['grid']))),
                           mass_change_max_K=float(np.max(np.abs(check['mass']-recipient['mass']))),
                           changed_pi_fields=[k for k in PI_MEMORY if canonical(check['memory'][k])!=canonical(recipient['memory'][k])],
                           changed_hold_fields=[k for k in HOLD_MEMORY if canonical(check['memory'][k])!=canonical(recipient['memory'][k])])
        del e,c,o;gc.collect();print('BRANCH_COMPLETE',name,flush=True)
    result=dict(status='complete_verified',case=case,smoke=smoke,protocol_sha256=sha(OUT/'protocol.json'),
                original_warmup_parity_steps=case['warmup'],unedited_original_continuation_parity_steps=case['steps'],
                exact_sham_steps=case['steps'],arms=results,donor_boiler=donor['boiler'],recipient_boiler=recipient['boiler'],
                seconds=None,scope=json.loads((OUT/'protocol.json').read_text())['scope'])
    write(OUT/('smoke.json' if smoke else case['weather']+'__'+case['day']+'.json'),result)


def mean(values):return sum(values)/len(values)


def main():
    a=argparse.ArgumentParser();a.add_argument('--worker',type=int);a.add_argument('--smoke',action='store_true');args=a.parse_args()
    plan=make_plan();OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Locked protocol/source changed')
    if not path.exists():write(path,plan)
    cases=[dict(weather='phoenix_4',day='smoke',kind='integration',warmup=12,steps=6)] if args.smoke else plan['cases']
    if args.worker is not None:worker(cases[args.worker],args.smoke);return
    if not args.smoke:
        d=json.loads((OUT/'smoke.json').read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(path):raise ValueError('Smoke has not passed')
    for i,case in enumerate(cases):
        result=OUT/('smoke.json' if args.smoke else case['weather']+'__'+case['day']+'.json')
        if result.exists():
            d=json.loads(result.read_text())
            if d['status']!='complete_verified' or d['case']!=case or d['protocol_sha256']!=sha(path):raise ValueError('Cached result differs')
            continue
        write(OUT/'status.json',dict(status='running',stage='smoke' if args.smoke else 'factorial',completed=i,total=len(cases),case=case,updated_at=time.time()))
        with (OUT/('smoke.log' if args.smoke else case['weather']+'__'+case['day']+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(i)]+(['--smoke'] if args.smoke else []),stdout=log,stderr=subprocess.STDOUT,check=True)
    write(OUT/'status.json',dict(status='complete_verified',stage='smoke' if args.smoke else 'factorial',completed=len(cases),total=len(cases),updated_at=time.time()))


if __name__=='__main__':main()

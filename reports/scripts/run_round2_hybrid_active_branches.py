"""Activate fixed hybrid on public-occupied matched states; V12 prefix unchanged."""
import argparse
import copy
import csv
import gc
import json
import os
import random
import subprocess
import sys
import time
import numpy as np
from run_round2_hybrid_forecast import OUT,OLD,REGIMES,CASES,REPO,sha,write
from run_round2_room_dynamics import ROOT
from run_round2_joint_cooling import load_module
from round2_hybrid_forecast import trajectory,damped_path,simple_mask

ACTIVE=OUT/'active_branches'
NAMES=('persistence','linear','legacy','dynamic','damped','hybrid')


def checkpoint(index,occupied,fan):
    eligible=(index>=864) & occupied & np.any((fan==0)|(fan==2),axis=1)
    selected=np.flatnonzero(eligible)
    if not len(selected):raise ValueError('No public-occupied steady-state checkpoint')
    return int(index[selected[0]])


def plan():
    points=[];inputs={}
    for case in CASES:
        key='__'.join(case)
        with np.load(OLD/(key+'.npz'),allow_pickle=False) as z,np.load(REGIMES/(key+'.npz'),allow_pickle=False) as r:
            points.append(checkpoint(z['index'],z['occupied'],r['fan_state']))
        inputs[key]=dict(original=sha(OLD/(key+'.npz')),regimes=sha(REGIMES/(key+'.npz')))
    return dict(cases=CASES,checkpoints=points,inputs=inputs,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('run_round2_hybrid_active_branches.py','round2_hybrid_forecast.py','round2_room_dynamics.py','paper_predictive_baseline.py','round2_forecast_regimes.py')},
        hybrid_protocol_sha256=sha(OUT/'protocol.json'),
        selection='First index>=864 where current public globaloccupancy>0 and at leastone steadyfan region. All4select865; old864had publicoccupancy0 despite positive intervalrewardoccupancy. No error/outcome selection.',
        budget='Four unchangedV12 prefixes up to selected checkpoint;3constant-action branches x6steps percase. SameSAT1Kcolder andnativepressure+10% candidates, resetmodel percase. One worker.',
        gates='Must actually activate hybrid in everycase; alloutputsfinite, same firstbaseline step as originalCSV, exact causalpoint forecast replay through checkpoint. Report pooled endpoint>=5%improvement vsbest5baselines and <=5%percase regression, >=2cases actualactioneffect>=.02K. This active diagnostic cannot override failed percase factual gate or qualify control.',
        scope='Additional exposed-development diagnostic of fixed model; no parameter change/search, independent generalization, control, comfort or notebook qualification.')


def worker(index):
    from numba import njit,_helperlib
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_forecast_regimes import RegimeLabels
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    frozen=load_module('active_frozen_runner',ROOT/'run_round2_baselines.py');frozen.check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(s):
        random.setstate(s[0]);np.random.set_state(s[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(s[2]))
    protocol=json.loads((ACTIVE/'protocol.json').read_text());point=protocol['checkpoints'][index]
    building,weather=CASES[index];key=building+'__'+weather;folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');spec=env.action_spec();meta=ev.create_building_meta_data(env,folder)
    module=load_module('active_V12',ROOT/'policies/V12.py');base=module.FinalPolicy(meta,spec);bare=module.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);model=RoomDynamics(len(extract.zones));labels=RegimeLabels();obs,_=env.reset()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        original=[[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as z:oldpred=z['predictions']
    def physical(e):
        sim=e.building.simulator;temps=sim.building.get_zone_average_temps();rooms=sim.building.room_dict;out=[]
        for vid,_,_,_ in extract.zones:
            zones=[z for z in sim.hvac.get_zones_for_vav(vid) if z in temps];area=sum(len(rooms[z]) for z in zones)
            out.append(sum(temps[z]*len(rooms[z]) for z in zones)/area)
        return np.array(out)
    def advance(e,a):
        a=ev.validate_action(a,spec)
        for k,v in a.items():
            if not np.isfinite(v).all() or np.any(v<spec[k].low) or np.any(v>spec[k].high):raise ValueError('Invalid branch command')
        o,reward,end,trunc,_=e.step(a)
        if end or trunc:raise ValueError('Unexpected episode end')
        info,r=e.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if not np.isclose(-row[1],sum(row[2:5]),rtol=1e-5,atol=1e-10):raise ValueError('Reward closure differs')
        return o,row
    start=time.monotonic()
    for i in range(point+1):
        t=extract.temperatures(obs);previous=copy.deepcopy(legacy.previous_action)
        trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature;model.observe(t)
        action=legacy.get_action(obs);a0=bare.get_action(obs)
        if any(not np.array_equal(action[k],a0[k]) for k in action):raise ValueError('V12 action shadow differs')
        context=extract.context(obs)
        if previous is not None:
            x=extract.features(t,trend,model.fast,model.slow,context,previous)
            pred=np.stack([t,t+trend,t+legacy.model.predict(legacy.features(t,trend,obs,previous)),t+model.predict(x)])
            if not np.array_equal(pred,oldpred[i-1]):raise ValueError('Causal public predictions diverge')
            model.queue(x,t);fan,_,_,_=labels.update(x)
        if i==point:break
        obs,row=advance(env,action)
        if row!=original[i]:raise ValueError('Original V12 prefix differs')
    occupied=context['occupants']>0;simple=simple_mask(fan,occupied)
    if not occupied or not simple.any():raise ValueError('Hybrid did not activate')
    reference=model.forecast(extract,context,t,trend,previous,action)[1:]
    saved=rng();factor=env.building.simulator._solver._factorization;trials=[]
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
        if dynamic is None:raise ValueError('Nonfinite learned trajectory')
        dynamic=dynamic[1:];v=t.copy();slope=trend.copy();old=[]
        for j in range(7):
            delta=legacy.model.predict(legacy.features(v,slope,obs,previous if j==0 else a));v=v+delta;slope=delta;old.append(v.copy())
        forecasts=dict(persistence=np.tile(t,(6,1)),linear=np.array([t+h*trend for h in range(2,8)]),legacy=np.array(old)[1:],
            dynamic=dynamic,damped=damped_path(t,trend,np.arange(2,8)),hybrid=trajectory(t,trend,reference,dynamic,fan,occupied))
        e=copy.deepcopy(env,{id(factor):factor} if factor is not None else {})
        if np.shares_memory(e.building.simulator.building.temp,env.building.simulator.building.temp):raise ValueError('Branch arrays shared')
        restore(saved);actual=[];rows=[]
        for j in range(6):
            _,row=advance(e,a);actual.append(physical(e).tolist());rows.append(row)
        if name=='constant_V12' and rows[0]!=original[point]:raise ValueError('First baseline action no longer matches V12')
        trials.append(dict(name=name,action={k:v.tolist() for k,v in a.items()},forecasts={k:v.tolist() for k,v in forecasts.items()},actual=actual,rows=rows))
        del e;gc.collect()
    write(ACTIVE/(key+'.json'),dict(status='complete_verified',protocol_sha256=sha(ACTIVE/'protocol.json'),checkpoint=point,
        exact_original_prefix_steps=point,exact_prediction_frames=point,public_occupants=float(context['occupants']),
        simple_regions=int(simple.sum()),regions=len(simple),trials=trials,seconds=time.monotonic()-start))
    print('ACTIVE_HYBRID_COMPLETE',key,point,flush=True)


def review():
    errors={};cases=[];inputs={};informative=0
    for case in CASES:
        key='__'.join(case);path=ACTIVE/(key+'.json');d=json.loads(path.read_text())
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(ACTIVE/'protocol.json') or not d['simple_regions'] or d['public_occupants']<=0:raise ValueError('Inactive/incomplete result')
        if len(d['trials'])!=3:raise ValueError('Wrong active budget')
        values={};a0=np.array(d['trials'][0]['actual']);effect=0.
        for trial in d['trials']:
            actual=np.array(trial['actual']);effect=max(effect,float(np.mean(abs(actual[-1]-a0[-1]))))
            for name in NAMES:
                p=np.array(trial['forecasts'][name])
                if p.shape!=actual.shape or not np.isfinite(p).all():raise ValueError('Bad active forecast path')
                e=p[-1]-actual[-1];errors.setdefault(name,[]).append(e);values.setdefault(name,[]).append(e)
            delta=np.array(trial['forecasts']['hybrid'])-np.array(d['trials'][0]['forecasts']['hybrid'])
            ref=np.array(trial['forecasts']['dynamic'])-np.array(d['trials'][0]['forecasts']['dynamic'])
            if not np.allclose(delta,ref,atol=1e-12,rtol=0):raise ValueError('Action response changed')
        informative+=effect>=.02;cases.append(dict(building=case[0],weather=case[1],mae_K={k:float(np.mean(abs(np.concatenate(v)))) for k,v in values.items()},action_effect_K=effect,simple_regions=d['simple_regions']))
        inputs[key]=sha(path)
    metrics={k:dict(mae_K=float(np.mean(abs(np.concatenate(v)))),rmse_K=float(np.sqrt(np.mean(np.concatenate(v)**2)))) for k,v in errors.items()}
    gates=dict(endpoint=metrics['hybrid']['mae_K']<=.95*min(metrics[k]['mae_K'] for k in NAMES[:-1]),
        no_case_endpoint_regression=all(c['mae_K']['hybrid']<=1.05*min(c['mae_K'][k] for k in NAMES[:-1]) for c in cases),informative_action_cases=informative>=2)
    write(ACTIVE/'verified_review.json',dict(status='complete_verified',protocol_sha256=sha(ACTIVE/'protocol.json'),case_sha256=inputs,metrics=metrics,gates=gates,cases=cases,
        scope='Fixed hybrid actually active at public-occupied checkpoint865. Exposed diagnostic only. Does not override factual per-case failure or qualify control.'))
    print(json.dumps(dict(status='complete_verified',metrics=metrics,gates=gates),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args();ACTIVE.mkdir(parents=True,exist_ok=True);protocol=plan();path=ACTIVE/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Active protocol/source changed')
    if not path.exists():write(path,protocol)
    if args.worker is not None:worker(args.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);out=ACTIVE/(key+'.json')
        if out.exists():
            if json.loads(out.read_text())['protocol_sha256']!=sha(path):raise ValueError('Stale active branch')
            continue
        with (ACTIVE/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Active branch failed: '+key)
    review()


if __name__=='__main__':main()

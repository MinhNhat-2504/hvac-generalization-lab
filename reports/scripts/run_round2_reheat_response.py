"""Common-state single-valve response branches, fixed non-valve commands."""
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
import numpy as np
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write,load_module
from round2_reheat_response import BRANCHES,valve_branch

OUT=REPO/'experiments/round2/analysis/reheat_response'
SHARED=REPO/'experiments/round2/analysis/schedule_forcing'
REGIMES=REPO/'experiments/round2/analysis/forecast_regimes'
WINDOWS=((288,864),(864,882))


def plan():
    cases=[]
    for case in CASES:
        key='__'.join(case)
        with np.load(REGIMES/(key+'.npz'),allow_pickle=False) as r,np.load(SHARED/(key+'.npz'),allow_pickle=False) as s:
            heat=np.any((r['fan_state'][:881]==2)&(r['features'][:881,:,6]>1e-5),axis=1)
            candidates=[s['index'][(s['index']>=lo)&(s['index']<hi)&s['occupied']&heat].tolist() for lo,hi in WINDOWS]
        cases.append(dict(case=case,candidates=candidates,shared_json_sha256=sha(SHARED/(key+'.json')),shared_arrays_sha256=sha(SHARED/(key+'.npz')),regimes_sha256=sha(REGIMES/(key+'.npz'))))
    return dict(cases=cases,seed=20261202,steps=882,branch_steps=6,branches=BRANCHES,manifest_sha256=sha(ROOT/'manifest.json'),
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_reheat_response.py','test_round2_reheat_response.py','run_round2_reheat_response.py','review_round2_reheat_response.py')},
        selection='For eachfixedwindow[288,864),[864,882):earliestoldpublicoccupied/pastfansteady/reheatpositive frame withcurrentV12pump/fanon andpositivepublicreheatproxy. SelectlowestnumericVAVamongcurrenteligible. One target perwindow;emptywindow/case retained. No targeterror/thermalbranch outcome selection.',
        intervention='Deepcopy same nativeV12environment includingthermalgrid/mass/boiler/HVACsettings/observationtime;restore same Python/NumPy/NumbaRNG. Onlyonetargetreheatvalve changes:sham,down10percentagepoints,up10pp,fullclose(allclippednativefraction0..1). HoldallothercommandsincludingSAT/pressure/fan/damper/pump/water/recirc constant. Fivebranchesx6steps,atmost8states;oneworker.',
        primary='Fullclosureminusreference targettemperature afterfirst5min, comparedwithunchangedoldanchored action-response head. Verifyfirststepactualsolverflow andair-sideSAT andenteringwater matchreference, shamfulltrajectory exact. Ifrealheatdoesnotchange,sayuninformative;noforcingpump orchoosinganotherstateafteroutcome.',
        checks='All882nativeV12scalarrows/881sharedforecasts/targetsexact;finalinputgainbitwiseold. Firstreferencebranchstep exactCSV. Noenvironmentarrayalias,initialgrid/mass/boiler/timefingerprints identical,restoredRNGcommon,occupancy/timeequalallbranches. Actualsolverconductance/air-sideSAT/coilheat/watercapturedreadonly. First5minstrictisolation;later30minresponsesallowandreportmixedair/boilerfeedback,notclaimheldphysicalSAT ifitdrifts.',
        scope='Exposeddevelopment causal actuator-branch diagnostic,not newcontroller/physicalgainfit/comfortefficacy/independentvalidation. TemperatureeffectsconditionaloncurrentV12histories andboilerfeedback. No notebook or changedqualificationgate.')


def worker(index):
    specplan=json.loads((OUT/'protocol.json').read_text());item=specplan['cases'][index];key='__'.join(item['case'])
    if not any(item['candidates']):
        write(OUT/(key+'.json'),dict(status='no_public_support',protocol_sha256=sha(OUT/'protocol.json'),states=[],reason='No occupied steady-fan reheat-positive public frame in either fixed window'));return
    from numba import njit,_helperlib
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_schedule_forcing import ScheduleForcing
    from paper_predictive_baseline import PredictiveSupervisor
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import constants
    load_module('reheat_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(state):
        random.setstate(state[0]);np.random.set_state(state[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(state[2]))
    building,weather=item['case'];folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');spec=env.action_spec();meta=ev.create_building_meta_data(env,folder)
    mod=load_module('reheat_V12',ROOT/'policies/V12.py');base=mod.FinalPolicy(meta,spec);bare=mod.FinalPolicy(meta,spec)
    legacy=PredictiveSupervisor(base,enabled=False);extract=PublicRoomFeatures(base);filters=RoomDynamics(len(extract.zones));model=ScheduleForcing(len(extract.zones))
    with np.load(SHARED/(key+'.npz'),allow_pickle=False) as z:old={n:z[n] for n in z.files}
    with np.load(REGIMES/(key+'.npz'),allow_pickle=False) as z:fanstate=z['fan_state'][:881].copy()
    with np.load(REPO/'experiments/round2/analysis/channel_alignment'/(key+'.npz'),allow_pickle=False) as z:final_gain=z['gain_original'].copy()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:rows=[[float(r[n]) for n in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    def fingerprint(e):
        sim=e.building.simulator;b=sim.hvac.hot_water_system._heat_source;h=hashlib.sha256()
        for a in (sim.building.temp,sim._solver._mass_temp):h.update(np.ascontiguousarray(a).tobytes())
        h.update(str((e.current_simulation_timestamp.value,float(b._current_temperature),float(b._return_water_temperature_sensor))).encode());return h.hexdigest()
    def physical(e):
        sim=e.building.simulator;temps=sim.building.get_zone_average_temps();room=sim.building.room_dict;out=[]
        for v,_,_,_ in extract.zones:
            zones=[z for z in sim.hvac.get_zones_for_vav(v) if z in temps];area=sum(len(room[z]) for z in zones)
            out.append(sum(temps[z]*len(room[z]) for z in zones)/area)
        return out
    def advance(e,action):
        validated=ev.validate_action(action,spec)
        if any(not np.array_equal(validated[n],action[n]) for n in action):raise ValueError('Validation changed action')
        obs,reward,end,trunc,_=e.step(validated)
        if end or trunc:raise ValueError('Unexpected episode end')
        info,r=e.get_reward_info_and_response();row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        return obs,row
    telemetry=dict(active=False,coil={},solver=None)
    simclass=type(env.building.simulator);original_solve=simclass.finite_differences_timestep
    vavclass=type(next(iter(env.building.simulator.hvac.vavs.values())));original_heat=vavclass.compute_reheat_energy_rate
    def heat(self,supply,water):
        value=original_heat(self,supply,water)
        if telemetry['active']:telemetry['coil'][self.device_id()]=dict(heat_W=float(value),entering_water_K=float(water),supply_K=float(supply))
        return value
    def solve(self,*args,**kwargs):
        if telemetry['active'] and kwargs.get('air_side_conductance') is not None:
            telemetry['solver']={v:dict(conductance=float(g),flow_m3s=float(g)/(constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY),sat_K=float(t),**telemetry['coil'][v]) for v,g,t in zip(self._coupled_vavs,kwargs['air_side_conductance'],kwargs['supply_temperature'])}
        return original_solve(self,*args,**kwargs)
    simclass.finite_differences_timestep=solve;vavclass.compute_reheat_energy_rate=heat
    states=[];selected=set();obs,_=env.reset();last_mode=None;exact=0
    try:
        for i in range(882):
            t=extract.temperatures(obs);previous=copy.deepcopy(legacy.previous_action);trend=np.zeros_like(t) if legacy.previous_temperature is None else t-legacy.previous_temperature
            filters.observe(t);model.observe(t);mode=int(float(obs[base.comfort_now_idx])>.5);age_mode=mode if last_mode is None else last_mode
            action=legacy.get_action(obs);shadow=bare.get_action(obs)
            if any(not np.array_equal(action[k],shadow[k]) for k in action):raise ValueError('V12 shadow action differs')
            context=extract.context(obs)
            if previous is not None:
                x=extract.features(t,trend,filters.fast,filters.slow,context,previous);b=model.base.background_features(x)
                pred=model.forecast(extract,context,t,b,previous,previous,1,age_mode,mode)[0]
                if not np.array_equal(pred,old['predictions'][i-1]):raise ValueError('Shared prediction differs')
                filters.queue(x,t);model.queue(x,t,age_mode);exact+=1
                for window,candidates in enumerate(item['candidates']):
                    if window in selected or i not in candidates:continue
                    current=extract.features(t,trend,filters.fast,filters.slow,context,action)
                    eligible=[j for j in range(len(t)) if fanstate[i-1,j]==2 and current[j,6]>1e-5 and current[j,9]>.5]
                    if not eligible:continue
                    target=min(eligible,key=lambda j:int(extract.zones[j][0].rsplit('_',1)[1]));vav=extract.zones[target][0];valve_index=extract.zones[target][2]['reheat_valve_percentage_command']
                    saved=rng();factor=env.building.simulator._solver._factorization;initial=fingerprint(env);branches=[]
                    for name in BRANCHES:
                        candidate,delta=valve_branch(action,valve_index,name)
                        predicted=model.base.forecast(extract,context,t,b,previous,candidate,7)[1:]
                        clone=copy.deepcopy(env,{id(factor):factor} if factor is not None else {})
                        if np.shares_memory(clone.building.simulator.building.temp,env.building.simulator.building.temp) or np.shares_memory(clone.building.simulator._solver._mass_temp,env.building.simulator._solver._mass_temp):raise ValueError('Branch dynamic arrays shared')
                        if fingerprint(clone)!=initial:raise ValueError('Initial branch state differs')
                        restore(saved);rng_hash=hashlib.sha256(pickle.dumps(rng())).hexdigest();telemetry['active']=True;actual=[];branchrows=[];trace=[]
                        for step in range(6):
                            telemetry['coil']={};telemetry['solver']=None
                            _,row=advance(clone,candidate);actual.append(physical(clone));branchrows.append(row);trace.append(copy.deepcopy(telemetry['solver']))
                            if trace[-1] is None:raise ValueError('Missing solver telemetry')
                        telemetry['active']=False
                        branches.append(dict(name=name,delta_fraction=delta,action={k:v.tolist() for k,v in candidate.items()},prediction=predicted.tolist(),actual=actual,rows=branchrows,telemetry=trace,initial_fingerprint=initial,initial_rng_sha256=rng_hash))
                        del clone;gc.collect()
                    restore(saved);selected.add(window)
                    states.append(dict(window=window,index=i,target=target,vav=vav,valve_index=valve_index,gain=model.base.gain.tolist(),branches=branches))
                    print('REHEAT_STATE_COMPLETE',key,i,vav,flush=True)
            nextobs,reward,end,trunc,_=env.step(ev.validate_action(action,spec))
            if end or trunc:raise ValueError('Unexpected prefix end')
            info,r=env.get_reward_info_and_response();row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
            if row!=rows[i]:raise ValueError('V12 scalar prefix differs')
            if previous is not None and not np.array_equal(extract.temperatures(nextobs),old['targets'][i-1]):raise ValueError('Shared target differs')
            obs=nextobs;last_mode=mode
            if (i+1)%288==0:print('REHEAT_PREFIX',key,i+1,'/882',flush=True)
    finally:simclass.finite_differences_timestep=original_solve;vavclass.compute_reheat_energy_rate=original_heat
    if not np.array_equal(model.base.gain,final_gain):raise ValueError('Final inherited gain differs')
    write(OUT/(key+'.json'),dict(status='complete_exact_prefix',protocol_sha256=sha(OUT/'protocol.json'),exact_scalar_steps=882,exact_prediction_frames=exact,
        final_gain_exact=True,states=states,unselected_windows=[w for w in range(2) if w not in selected]))
    print('REHEAT_CASE_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);locked=json.loads(json.dumps(plan()));file=OUT/'protocol.json'
    if file.exists() and json.loads(file.read_text())!=locked:raise ValueError('Locked reheat protocol differs')
    if not file.exists():write(file,locked)
    if a.worker is not None:worker(a.worker);return
    for i,c in enumerate(CASES):
        result=OUT/('__'.join(c)+'.json')
        if result.exists():
            if json.loads(result.read_text())['protocol_sha256']!=sha(file):raise ValueError('Stale reheat output')
            continue
        with result.with_suffix('.log').open('w') as log:r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Reheat worker failed '+str(c))
    print('ALL_REHEAT_CASES_COMPLETE',flush=True)


if __name__=='__main__':main()

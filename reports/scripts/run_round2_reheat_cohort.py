"""Expanded same-state valve response collection on six frozen training buildings."""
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
import time
import numpy as np
from run_round2_room_dynamics import REPO,ROOT,sha,write,load_module
from round2_reheat_ladder import BRANCHES,WINDOWS,ladder_action,candidate_window,select_region

OUT=REPO/'experiments/round2/analysis/reheat_cohort'
BUILDINGS=(1,2,4,5,7,8)
CLIMATES=('denver','fairbanks','phoenix')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);cases=[]
    for number in BUILDINGS:
        building=f'building_train_{number}';directory=ROOT/'smart_buildings/training_scenarios'/building
        for climate in CLIMATES:
            matches=sorted(p for p in directory.iterdir() if p.is_dir() and p.name.startswith(climate+'_'))
            if len(matches)!=1:raise ValueError('Ambiguous frozen case')
            weather=matches[0].name;scalar=ROOT/'results/training'/f'{building}__{weather}__V12.csv'
            if not scalar.exists():raise ValueError('Missing reference CSV')
            cases.append(dict(building=building,weather=weather,config_sha256=sha(matches[0]/'config.gin'),scalar_sha256=sha(scalar)))
    names=('round2_reheat_ladder.py','test_round2_reheat_ladder.py','run_round2_reheat_cohort.py','review_round2_reheat_cohort.py')
    plan=dict(cases=cases,seed=20261202,prefix_steps=882,branch_steps=7,physical_horizon_steps=6,branches=BRANCHES,windows=WINDOWS,
        sources={n:sha(REPO/'reports/scripts'/n) for n in names},manifest_sha256=sha(ROOT/'manifest.json'),policy_sha256=sha(ROOT/'policies/V12.py'),
        selection='Allsixpublishedtrainingbuildings x Denver/Fairbanks/Phoenix =18cases. Earliesteligible publicV12frame in eachfixedwindow:unoccupied432<=i<864 andheadcount0;arrival864<=i<882 andheadcount>0. Requirecurrentpublicinputq>1e-8,valve>0,water>SAT,pumpon. LowestnumericeligibleVAV. AtmostoneVAVperwindow. Nooutcomeselection,replacementorforcedpump;absence retained. Allbuildings exposedtraining,4additionalbeyondrecenttwobuildingprefixes,NOTunseenconfirmation.',
        interventions='Atmost36same-statecheckpoints x8branches x7steps. Reference,exactsham,andabsolutevalvefractions0,.05,.10,.25,.50,1. AllothercommandsheldincludingAHU/SAT/airpressure/damper/recirc/HWS/pump. Copyenvironment,sharedimmutablefactorizationonly;grid/massarrayaliasforbidden;initialthermal/boiler/clockfingerprintandPython/NumPy/NumbaRNGsame. Primarycontrastclosureminusreference atphysical5min. Full5..30mincurveandpublicsensor2..7 alignment,rawcoil/solvertelemetryseparateprivatediagnostic labels,NOTpredictorfeatures. Latermixedair/boilerfeedbackreported.',
        checks='Every882stepnativeV12scalarandactionshadowexact;firstreferencebranchrowexactCSV;sham7stepfulltemps/publicsensor/reward/telemetryexact;onlyonevalvechange;actualvalvesettingdeliveryverified;sameclock/occupancyandinitialstate/RNG. Firststepflow/SAT/coilenteringwaterisolationmeasured,notassumed. Keepweak/zero/nonisolatedstateswithflags;donotfitresponsecontrolleronprivatefields. PrefixpublicT/action/raw/metadataandprivatephysicaltargetsseparatecolumns.',
        analysis='Reporteachcase/windowincludingabsent,numerator/denominatorsbybuilding/climate/window. FullclosuretargetKandcoilW;laddermonotonicity/flatsegmentsatfirststepalongwithsmallpositivevalvevsclosure. Primary5minseparatefrom30minfeedback. Bootstrap/CIfit/newcontrollernotplanned. Expandedactuator-data study,not independentperformanceconfirmation orKaggle/comfortgain. No notebook export.')
    path=OUT/'protocol.json';value=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Frozen response cohort differs')
    if not path.exists():write(path,value)
    print('REHEAT_COHORT_LOCKED',sha(path),len(cases),'cases',flush=True)


def verify_plan():
    plan=json.loads((OUT/'protocol.json').read_text())
    if plan['manifest_sha256']!=sha(ROOT/'manifest.json') or plan['policy_sha256']!=sha(ROOT/'policies/V12.py'):raise ValueError('Frozen simulator/policy differs')
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Frozen cohort source differs')
    return plan


def worker(index):
    plan=verify_plan();item=plan['cases'][index];building=item['building'];weather=item['weather'];key=building+'__'+weather
    folder=ROOT/'smart_buildings/training_scenarios'/building/weather;scalar=ROOT/'results/training'/(key+'__V12.csv')
    if sha(folder/'config.gin')!=item['config_sha256'] or sha(scalar)!=item['scalar_sha256']:raise ValueError('Case reference differs')
    from numba import njit,_helperlib
    from round2_room_dynamics import PublicRoomFeatures
    from round2_online_reheat import public_inputs
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import constants
    load_module('cohort_frozen_manifest',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed(n):np.random.seed(n)
    random.seed(plan['seed']);np.random.seed(plan['seed']);seed(plan['seed'])
    def rng():return copy.deepcopy((random.getstate(),np.random.get_state(),_helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())))
    def restore(value):
        random.setstate(value[0]);np.random.set_state(value[1]);_helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(),copy.deepcopy(value[2]))
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    module=load_module('cohort_unchanged_V12',ROOT/'policies/V12.py');policy=module.FinalPolicy(meta,spec);shadow=module.FinalPolicy(meta,spec)
    extract=PublicRoomFeatures(policy);vavs=[z[0] for z in extract.zones]
    with scalar.open() as f:reference_rows=[[float(r[n]) for n in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    def fingerprint(e):
        sim=e.building.simulator;boiler=sim.hvac.hot_water_system._heat_source;digest=hashlib.sha256()
        for a in (sim.building.temp,sim._solver._mass_temp):digest.update(np.ascontiguousarray(a).tobytes())
        digest.update(str((e.current_simulation_timestamp.value,float(boiler._current_temperature),float(boiler._return_water_temperature_sensor))).encode())
        return digest.hexdigest()
    def physical(e):
        sim=e.building.simulator;temps=sim.building.get_zone_average_temps();room=sim.building.room_dict;out=[]
        for v in vavs:
            zones=[z for z in sim.hvac.get_zones_for_vav(v) if z in temps];area=sum(len(room[z]) for z in zones)
            out.append(sum(temps[z]*len(room[z]) for z in zones)/area)
        return out
    def advance(e,action):
        validated=ev.validate_action(action,spec)
        if any(not np.array_equal(validated[n],action[n]) for n in action):raise ValueError('Validation changes command')
        obs,reward,end,trunc,_=e.step(validated)
        if end or trunc:raise ValueError('Unexpected episode end')
        info,r=e.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        return obs,row
    box=dict(active=False,coil={},solver=None)
    simclass=type(env.building.simulator);oldsolve=simclass.finite_differences_timestep
    vavclass=type(next(iter(env.building.simulator.hvac.vavs.values())));oldheat=vavclass.compute_reheat_energy_rate
    def heat(self,supply,water):
        result=oldheat(self,supply,water)
        if box['active']:box['coil'][self.device_id()]=dict(heat_W=float(result),entering_water_K=float(water),supply_K=float(supply),valve_fraction=float(self.reheat_valve_setting))
        return result
    def solve(self,*args,**kwargs):
        if box['active'] and kwargs.get('air_side_conductance') is not None:
            box['solver']={v:dict(flow_m3s=float(g)/(constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY),sat_K=float(t),**box['coil'][v]) for v,g,t in zip(self._coupled_vavs,kwargs['air_side_conductance'],kwargs['supply_temperature'])}
        return oldsolve(self,*args,**kwargs)
    simclass.finite_differences_timestep=solve;vavclass.compute_reheat_energy_rate=heat
    metadata_keys=('n_discrete_action','n_continuous_action','zone_temp_indices','observation_field_names','ahu_zone_assignments','num_floors','morning_start_hour','evening_start_hour','comfort_temp_window','eco_temp_window','time_zone','observation_normalization_metadata','action_normalization_metadata')
    public_metadata=json.loads(json.dumps({k:meta[k] for k in metadata_keys},default=lambda value:value.tolist() if isinstance(value,np.ndarray) else str(value)))
    states=[];selected=set();prefix=[];obs,_=env.reset()
    try:
        for i in range(plan['prefix_steps']):
            temperature=extract.temperatures(obs);action=policy.get_action(obs);check=shadow.get_action(obs)
            if any(not np.array_equal(action[n],check[n]) for n in action):raise ValueError('V12 action shadow differs')
            context=extract.context(obs);u,h,raw=public_inputs(extract,context,temperature,action)
            available=candidate_window(i,context['occupants'])
            target=select_region(raw,bool(action['discrete_action'][policy.water_discrete_idx]),vavs) if available else None
            if target is not None:
                for window in available:
                    if window in selected:continue
                    vav=vavs[target];valve=extract.zones[target][2]['reheat_valve_percentage_command'];saved=rng();initial=fingerprint(env)
                    factor=env.building.simulator._solver._factorization;branches=[]
                    for name in BRANCHES:
                        candidate,fraction,delta=ladder_action(action,valve,name)
                        clone=copy.deepcopy(env,{id(factor):factor} if factor is not None else {})
                        for a,b in ((clone.building.simulator.building.temp,env.building.simulator.building.temp),(clone.building.simulator._solver._mass_temp,env.building.simulator._solver._mass_temp)):
                            if np.shares_memory(a,b):raise ValueError('Shared dynamic branch array')
                        if fingerprint(clone)!=initial:raise ValueError('Initial state differs')
                        restore(saved);rng_hash=hashlib.sha256(pickle.dumps(rng())).hexdigest();actual=[];sensors=[];rows=[];telemetry=[];box['active']=True
                        for step in range(plan['branch_steps']):
                            box['coil']={};box['solver']=None;nextobs,row=advance(clone,candidate)
                            if box['solver'] is None:raise ValueError('Missing solver telemetry')
                            actual.append(physical(clone));sensors.append(extract.temperatures(nextobs).tolist());rows.append(row);telemetry.append(copy.deepcopy(box['solver']))
                        box['active']=False
                        branches.append(dict(name=name,valve_fraction=fraction,delta_fraction=delta,action={n:a.tolist() for n,a in candidate.items()},
                            private_physical_temperature_K=actual,public_received_temperature_K=sensors,rows=rows,private_telemetry=telemetry,initial_fingerprint=initial,initial_rng_sha256=rng_hash))
                        del clone;gc.collect()
                    restore(saved);selected.add(window)
                    if any(branches[0][n]!=branches[1][n] for n in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry','initial_fingerprint','initial_rng_sha256')):raise ValueError('Sham differs')
                    if branches[0]['rows'][0]!=reference_rows[i]:raise ValueError('Reference first step differs')
                    states.append(dict(window=window,index=i,target=int(target),vav=vav,valve_index=int(valve),public_origin=dict(received_temperature_K=temperature.tolist(),raw_flow_valve_supply_water_pressure=raw.tolist(),nonheat_inputs=u.tolist(),coil_hypotheses=h.tolist(),headcount=float(context['occupants']),comfort_mode=int(float(obs[policy.comfort_now_idx])>.5)),branches=branches))
                    print('COHORT_STATE_COMPLETE',key,window,i,vav,flush=True)
                    write(OUT/(key+'.checkpoint.json'),dict(protocol_sha256=sha(OUT/'protocol.json'),states=states,prefix_steps=i))
            prefix.append(dict(index=i,headcount=float(context['occupants']),comfort_mode=int(float(obs[policy.comfort_now_idx])>.5),raw=raw.tolist(),nonheat_inputs=u.tolist(),received_temperature_K=temperature.tolist(),command={n:a.tolist() for n,a in action.items()},pump_on=int(action['discrete_action'][policy.water_discrete_idx])))
            obs,row=advance(env,action)
            prefix[-1]['next_received_temperature_K']=extract.temperatures(obs).tolist()
            if row!=reference_rows[i]:raise ValueError('Native V12 scalar prefix differs')
            if (i+1)%144==0:
                print('COHORT_PREFIX',key,i+1,'/882',flush=True)
                write(OUT/'current_worker.json',dict(status='running',case=key,prefix_steps=i+1,total_prefix_steps=882,states=len(states),updated_at=time.time()))
    finally:simclass.finite_differences_timestep=oldsolve;vavclass.compute_reheat_energy_rate=oldheat
    path=OUT/(key+'.json');write(path,dict(status='complete_exact_prefix',protocol_sha256=sha(OUT/'protocol.json'),case=item,steps=882,vavs=vavs,public_metadata=public_metadata,states=states,unselected_windows=[w[0] for w in WINDOWS if w[0] not in selected],public_prefix=prefix))
    write(OUT/'current_worker.json',dict(status='complete',case=key,prefix_steps=882,states=len(states),updated_at=time.time()))
    print('COHORT_CASE_COMPLETE',key,len(states),'states',flush=True)


def run():
    plan=verify_plan();started=time.monotonic()
    for index,item in enumerate(plan['cases']):
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
        if path.exists():
            if json.loads(path.read_text())['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Stale result')
            continue
        write(OUT/'status.json',dict(status='running',completed=index,total=len(plan['cases']),case=key,updated_at=time.time(),elapsed_seconds=time.monotonic()-started))
        with (OUT/(key+'.log')).open('a') as log:code=subprocess.run([sys.executable,'-u',__file__,'worker','--index',str(index)],stdout=log,stderr=subprocess.STDOUT).returncode
        if code:
            write(OUT/'status.json',dict(status='failed',case=key,completed=index,total=len(plan['cases']),error='Inspect worker log'));raise RuntimeError('Cohort worker failed '+key)
        print('COHORT_JOB_COMPLETE',index+1,'/',len(plan['cases']),key,flush=True)
    write(OUT/'status.json',dict(status='reviewing',completed=len(plan['cases']),total=len(plan['cases']),updated_at=time.time()))
    code=subprocess.run([sys.executable,str(REPO/'reports/scripts/review_round2_reheat_cohort.py')]).returncode
    if code:
        write(OUT/'status.json',dict(status='failed',stage='review',completed=len(plan['cases']),total=len(plan['cases']),updated_at=time.time()))
        raise RuntimeError('Cohort review failed; recorded data preserved')
    write(OUT/'status.json',dict(status='complete_verified',completed=len(plan['cases']),total=len(plan['cases']),updated_at=time.time(),elapsed_seconds=time.monotonic()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run','worker'));parser.add_argument('--index',type=int);a=parser.parse_args()
    worker(a.index) if a.command=='worker' else globals()[a.command]()

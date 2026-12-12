"""Locked predictive-baseline development and thermal-history diagnostics.

Separate from every completed cohort. Each result is atomic, hash-bound and
revalidated on resume. No interrupted episode is called a checkpoint.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import zipfile

REPO=Path(__file__).resolve().parents[2]
RUN=REPO/'experiments/runs/paper_dynamic_study_20261109'
SCENARIOS=Path('smart_buildings/holdout_paper_dynamic_20261109')
GRID=[dict(horizon=h,effort_weight=w) for h in (6,12) for w in (.001,.01,.1)]
DEV=[('building_9001','atlanta_4'),('building_9001','singapore_2'),('building_9002','atlanta_4'),('building_9002','singapore_2')]
WEATHER=['denver_4','singapore_5']
SEED=2026111300
REWARD_RTOL=4*2**-23  # Four independently rounded protobuf float32 fields.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)
def immutable(p,d):
    if Path(p).exists():
        if read(p)!=d:raise ValueError('immutable file differs: '+str(p))
    else:write(p,d)
def check_hashes(items):
    for n,h in items.items():
        p=(REPO/n).resolve()
        if not p.is_relative_to(REPO) or sha(p)!=h:raise ValueError('source/input mismatch '+n)

def plan():
    target=RUN/'protocol.json'
    if target.exists():return locked()
    prior=read(REPO/'reports/paper_submission/generated/full_factorial/plan.json')
    frozen=prior['frozen_source_sha256'];check_hashes(frozen)
    extra={n:sha(REPO/n) for n in ('reports/scripts/paper_predictive_baseline.py','reports/scripts/paper_thermal_interventions.py','reports/scripts/run_paper_dynamic_study.py','reports/scripts/probe_paper_branches.py','reports/scripts/paper_full_mechanism.py','reports/scripts/run_paper_final_transfer.py','reports/scripts/paper_robustness_tools.py','reports/scripts/run_paper_lastmile.py')}
    inputs={}
    for b,w in DEV:
        folder=REPO/'smart_buildings/holdout_scenarios/dev'/b/w
        for p in sorted(folder.iterdir()):
            if p.is_file():inputs[p.relative_to(REPO).as_posix()]=sha(p)
    import yaml
    for w in WEATHER:
        p=REPO/'smart_buildings/weather'/(w+'.yaml');inputs[p.relative_to(REPO).as_posix()]=sha(p)
        csv=REPO/'smart_buildings/weather'/yaml.safe_load(p.read_text())['weather_csv'];inputs[csv.relative_to(REPO).as_posix()]=sha(csv)
    tasks=[]
    for b,w in DEV:
        for arm in ['V10','full','reserve_only']+['predictive_'+str(i) for i in range(6)]:
            tasks.append(dict(kind='development',building=b,weather=w,arm=arm,steps=4032))
        tasks.append(dict(kind='mechanism',building=b,weather=w,warmup=576,steps=288))
    smoke=[dict(kind='smoke',building='building_9002',weather='singapore_2',arm='predictive_0',steps=864),
           dict(kind='smoke',building='building_9002',weather='singapore_2',arm='parity',steps=48),
           dict(kind='mechanism_smoke',building='building_9002',weather='singapore_2',warmup=12,steps=12)]
    inventory={f.relative_to(REPO).as_posix():sha(f) for pattern in ('protocol.json','cohort.json') for f in (REPO/'experiments/runs').rglob(pattern) if not f.is_relative_to(RUN)}
    d=dict(status='protocol_locked_before_development_and_fresh_outcomes',version=1,preserved_frozen_sha256=frozen,source_sha256=extra,input_sha256=inputs,prior_exposure_inventory_sha256=inventory,v10_parameters=prior['v10_parameters'],development_grid=GRID,development_tasks=tasks,smoke_tasks=smoke,
           baseline_scope='Limited-action online learned receding-horizon supervisor backed by V10; constant candidate over horizon, no run/water/damper optimization. Not a standalone full-plant MPC/RL comparison.',
           information='Only public current/past observations, action metadata and previous commands. No reward/simulator state/offline holdout model fit. Model reset independently every episode. Assumed one-step sensor age; sensitivity not calibrated here.',
           development_budget='6 fixed settings x4 reused 4032-step scenarios=24 baseline episodes; 12 reference episodes. All results retained. Selection minimum equal-scenario mean total loss; ties grid index. Not equal lifetime tuning budget: existing controller was tuned earlier.',
           selected_hyperparameters='One development winner frozen before generating new buildings. Never change grid, warmup, features or selection after looking at fresh outcomes.',
           mechanism=dict(cases='2 reused buildings x ATL4/SG2; all four combinations, no failure-based selection',branch='After exactly576 steps, continue288 steps; morning windows use original scorer clock and actual occupancy',recipient='full trajectory; donor V10 trajectory at same geometry/clock',arms='2^3 factorial: full temperature grid (not pure air), solver interior mass, joint PI/hold/water-integral memory; plus no-edit sham',fixed='Recipient HVAC/device state, observation queue, projection history and exogenous future stream retained',limits='Conditional simulator state edits can introduce energy discontinuities; grid includes walls as well as air. Not deployable commands or isolated total mediation. PI/hold memory edited jointly, not all internal controller state.'),
           fresh=dict(count=8,seed_start=SEED,max_attempts=120,weather=WEATHER,steps=8640,arms=['V10','full','reserve_only','selected_predictive'],episodes=64,scope='New generated buildings, reused known weather windows; never pooled with192/72/96'),
           primary='Fresh full versus selected_predictive relative mean total loss; negative favors full. Report all morning and tail outcomes even if primary is unfavorable.',
           analysis=dict(clusters=8,bootstrap_draws=10000,seed=731,secondary='All other arm contrasts, morning and tail summaries unadjusted; small8-cluster uncertainty disclosed'),
           acceptance='No new notebook or safety claim. Smoke parity, causal online-learning tests, branch sham and finite/clock/reward checks mandatory. All failed jobs remain visible; no reward exclusions. Per-step reward tolerance4*2^-23 accounts for4independently rounded protobuf float32 fields; returned reward must also exactly equal scorer reward, detecting rejected actions. Old studies/tolerances unchanged.',
           budget=dict(development_episodes=36,mechanism_cases=4,mechanism_continuations_per_case=9,integration_jobs=3,fresh_episodes=64,max_workers=4))
    immutable(target,d);print('DYNAMIC_PROTOCOL_LOCKED',sha(target),flush=True);return d

def locked():
    p=read(RUN/'protocol.json');check_hashes(p['preserved_frozen_sha256']);check_hashes(p['source_sha256']);check_hashes(p['input_sha256']);return p
def name(t):return '__'.join(str(t[k]) for k in ('kind','building','weather')+ (('arm',) if 'arm' in t else ()))
def path_for(t):return RUN/'jobs'/(name(t)+'.result.json')

def cohort():
    c=read(RUN/'cohort.json');p=locked()
    if c['protocol_sha256']!=sha(RUN/'protocol.json') or c['selection_sha256']!=sha(RUN/'selection.json'):raise ValueError('cohort lock differs')
    if len(c['buildings'])!=8 or len(set(c['buildings']))!=8:raise ValueError('need8unique buildings')
    expected=[dict(kind='fresh',building=b,weather=w,arm=a,steps=8640) for b in c['buildings'] for w in WEATHER for a in p['fresh']['arms']]
    if c['tasks']!=expected:raise ValueError('fresh cohort grid differs')
    check_hashes(c['input_sha256']);return c

def make(meta,spec,arm,p):
    from paper_full_mechanism import make_controller
    if arm.startswith('predictive_') or arm in ('selected_predictive','parity'):
        from paper_predictive_baseline import PredictiveSupervisor
        setting=read(RUN/'selection.json')['setting'] if arm=='selected_predictive' else GRID[int(arm.split('_')[-1])] if arm!='parity' else GRID[0]
        return PredictiveSupervisor(make_controller(meta,spec,p['v10_parameters'],'V10'),**setting,enabled=arm!='parity')
    return make_controller(meta,spec,p['v10_parameters'],arm)

def initialize(t,p,arm=None):
    from smart_buildings import evaluate as ev
    root=SCENARIOS if t['kind']=='fresh' else Path('smart_buildings/holdout_scenarios/dev')
    folder=REPO/root/t['building']/t['weather'];env=ev.load_hybrid_environment(folder/'config.gin')
    meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();policy=make(meta,spec,arm or t['arm'],p)
    obs,_=env.reset();return env,meta,spec,policy,obs

def score_row(env,reward):
    info,response=env.get_reward_info_and_response()
    row=[info.start_timestamp.seconds+info.start_timestamp.nanos/1e9,float(reward),-.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),.2*float(response.normalized_carbon_emission),bool(response.total_occupancy>0)]
    if float(reward)!=float(response.agent_reward_value):raise ValueError('environment action rejection or scorer/returned reward mismatch')
    if not all(math.isfinite(x) for x in row[:5]) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=REWARD_RTOL,abs_tol=1e-12):raise ValueError('invalid reward decomposition '+repr(row))
    return row,response

def rollout(t,p):
    import numpy as np
    from smart_buildings import evaluate as ev
    from hvaclab.offhours_hold_worker import MorningAccumulator
    from paper_robustness_tools import tail_metrics
    env,meta,spec,policy,obs=initialize(t,p);epoch=env.current_simulation_timestamp.value/1e9
    accumulator=MorningAccumulator(meta['time_zone'],simulation_clock_naive=env.current_simulation_timestamp.tz is None)
    shadow=make(meta,spec,'V10',p) if t['arm']=='parity' else None
    rows=[];started=time.monotonic();controller_seconds=0.
    for i in range(t['steps']):
        tick=time.perf_counter();action=ev.validate_action(policy.get_action(obs),spec);controller_seconds+=time.perf_counter()-tick
        if shadow is not None:
            expected=ev.validate_action(shadow.get_action(obs),spec)
            if any(not np.array_equal(action[k],expected[k]) for k in action):raise ValueError('disabled supervisor parity failed')
        obs,reward,end,trunc,_=env.step(action);row,response=score_row(env,reward)
        if row[0]!=epoch+(i+1)*300:raise ValueError('rollout clock differs')
        rows.append(row);accumulator.add(row[0],response)
        if (end or trunc) and i+1<t['steps']:raise ValueError('short episode')
        if (i+1)%288==0:print('HEARTBEAT',i+1,'/',t['steps'],flush=True)
    telemetry=policy.report() if hasattr(policy,'report') else {}
    telemetry['validated_controller_seconds']=controller_seconds
    if t['kind']=='smoke' and t['arm']=='predictive_0' and (telemetry.get('searches',0)<=0 or telemetry.get('candidate_evaluations',0)<=0):raise ValueError('predictive integration inactive')
    occupied=[r[2] for r in rows if r[5]]
    if not occupied and t['kind']!='smoke':raise ValueError('no occupied exposure in efficacy episode')
    return dict(rows=rows,means={k:float(np.mean([-r[1] if k=='loss' else r[j] for r in rows])) for k,j in (('loss',1),('comfort',2),('energy',3),('carbon',4))},morning=accumulator.days,tail=tail_metrics(occupied) if occupied else None,telemetry=telemetry,seconds=time.monotonic()-started,parity_steps=t['steps'] if shadow is not None else None)

def mechanism(t,p):
    import numpy as np
    from smart_buildings import evaluate as ev
    from hvaclab.offhours_hold_worker import MorningAccumulator
    from probe_paper_branches import numba_numpy_state
    from paper_thermal_interventions import snapshot,transplant,signature
    def rng():return random.getstate(),np.random.get_state(),numba_numpy_state()
    def restore(x):random.setstate(x[0]);np.random.set_state(x[1]);numba_numpy_state(x[2])
    initial=rng();donor_env,_,_,donor_policy,donor_obs=initialize(t,p,'V10');restore(initial);donor_exposure=[]
    for i in range(t['warmup']):
        donor_obs,_,end,trunc,_=donor_env.step(ev.validate_action(donor_policy.get_action(donor_obs),donor_env.action_spec()))
        if end or trunc:raise ValueError('short donor warmup')
        info,response=donor_env.get_reward_info_and_response();donor_exposure.append([info.start_timestamp.seconds+info.start_timestamp.nanos/1e9,float(response.total_occupancy)])
    donor=snapshot(donor_env,donor_policy);del donor_env,donor_policy,donor_obs;gc.collect()
    restore(initial);env,meta,spec,policy,obs=initialize(t,p,'full');restore(initial)
    for i in range(t['warmup']):
        obs,_,end,trunc,_=env.step(ev.validate_action(policy.get_action(obs),spec))
        if end or trunc:raise ValueError('short recipient warmup')
        info,response=env.get_reward_info_and_response()
        if [info.start_timestamp.seconds+info.start_timestamp.nanos/1e9,float(response.total_occupancy)]!=donor_exposure[i]:raise ValueError('donor/recipient occupancy or clock differ')
        if (i+1)%144==0:print('THERMAL_WARMUP',i+1,'/',t['warmup'],flush=True)
    saved_rng=rng();base_state=snapshot(env,policy);epoch=base_state['epoch'];factor=env.building.simulator._solver._factorization
    results={}
    for key,bits in [('sham',(0,0,0))]+[(''.join(map(str,b)),b) for b in itertools.product((0,1),repeat=3)]:
        e,c,o=copy.deepcopy((env,policy,obs),{id(factor):factor} if factor is not None else {})
        if np.shares_memory(e.building.simulator.building.temp,env.building.simulator.building.temp) or np.shares_memory(e.building.simulator._solver._mass_temp,env.building.simulator._solver._mass_temp):raise ValueError('shared dynamic arrays')
        audit=transplant(e,c,donor,*map(bool,bits));restore(saved_rng);rows=[];fingerprints=[]
        morning=MorningAccumulator(meta['time_zone'],simulation_clock_naive=e.current_simulation_timestamp.tz is None)
        for i in range(t['steps']):
            a=ev.validate_action(c.get_action(o),spec);o,reward,end,trunc,_=e.step(a);row,response=score_row(e,reward)
            if row[0]!=epoch+(i+1)*300:raise ValueError('branch clock differs')
            rows.append(row);morning.add(row[0],response)
            fingerprints.append(dict(action={k:np.asarray(v).tolist() for k,v in a.items()},observation=signature(o),grid=signature(e.building.simulator.building.temp),mass=signature(e.building.simulator._solver._mass_temp)))
            if end or trunc:raise ValueError('short branch')
        results[key]=dict(audit=audit,rows=rows,fingerprints=fingerprints,morning=morning.days,loss=float(np.mean([-r[1] for r in rows])),comfort=float(np.mean([r[2] for r in rows])))
        del e,c,o;gc.collect();print('THERMAL_ARM_COMPLETE',key,flush=True)
        if key=='000' and (results['sham']['rows']!=results['000']['rows'] or results['sham']['fingerprints']!=results['000']['fingerprints']):raise ValueError('exact sham replay failed; no further interventions permitted')
    return dict(branch_epoch=epoch,sham_exact_steps=t['steps'],warmup_occupancy_parity_steps=t['warmup'],arms=results,scope=p['mechanism'],donor_recipient_grid_difference_K=float(np.max(np.abs(donor['grid']-base_state['grid']))),donor_recipient_mass_difference_K=float(np.max(np.abs(donor['mass']-base_state['mass']))))

def validate(t,result):
    if result.get('status')!='complete_verified' or result['task']!=t or result['protocol_sha256']!=sha(RUN/'protocol.json'):raise ValueError('result identity differs')
    if 'arms' in result:
        if set(result['arms'])!={'sham'}|{''.join(map(str,b)) for b in itertools.product((0,1),repeat=3)} or result['sham_exact_steps']!=t['steps']:raise ValueError('incomplete factorial')
        groups=[x['rows'] for x in result['arms'].values()]
        if result['arms']['sham']['rows']!=result['arms']['000']['rows'] or result['arms']['sham']['fingerprints']!=result['arms']['000']['fingerprints']:raise ValueError('sham mismatch')
        first=result['arms']['000']['fingerprints'][0]['action']
        for arm in ('010','100','110'):
            if result['arms'][arm]['fingerprints'][0]['action']!=first:raise ValueError('hidden thermal state leaked into first controller command')
    else:
        groups=[result['rows']]
        if result['rows']:
            for k,j in (('loss',1),('comfort',2),('energy',3),('carbon',4)):
                recomputed=sum(-r[1] if k=='loss' else r[j] for r in result['rows'])/len(result['rows'])
                if not math.isclose(recomputed,result['means'][k],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('saved mean differs')
        if t.get('arm')=='parity' and result.get('parity_steps')!=t['steps']:raise ValueError('parity incomplete')
    for rows in groups:
        if len(rows)!=t['steps']:raise ValueError('short trace')
        for i,row in enumerate(rows):
            if len(row)!=6 or not all(math.isfinite(x) for x in row[:5]) or (i and row[0]!=rows[i-1][0]+300) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=REWARD_RTOL,abs_tol=1e-12):raise ValueError('invalid saved trace')
    if 'arms' not in result:
        from paper_robustness_tools import tail_metrics
        occupied=[r[2] for r in result['rows'] if r[5]]
        if not occupied and t['kind']!='smoke':raise ValueError('missing occupied exposure')
        expected=tail_metrics(occupied) if occupied else None
        if expected!=result['tail']:raise ValueError('saved tail differs')
        if t.get('arm')=='predictive_0' and t['kind']=='smoke' and result['telemetry'].get('searches',0)<=0:raise ValueError('inactive smoke')
    if t['kind']=='fresh' and (result.get('selection_sha256')!=sha(RUN/'selection.json') or result.get('cohort_sha256')!=sha(RUN/'cohort.json')):raise ValueError('selection/cohort differs')
    return result

def job(t):
    p=locked()
    if t['kind']=='fresh':allowed=cohort()['tasks']
    else:allowed=p['smoke_tasks']+p['development_tasks']
    if t not in allowed:raise ValueError('task not in locked protocol')
    out=path_for(t)
    if out.exists():validate(t,read(out));return
    result=mechanism(t,p) if t['kind'].startswith('mechanism') else rollout(t,p)
    result.update(status='complete_verified',task=t,protocol_sha256=sha(RUN/'protocol.json'))
    if t['kind']=='fresh':result.update(selection_sha256=sha(RUN/'selection.json'),cohort_sha256=sha(RUN/'cohort.json'))
    validate(t,result);write(out,result);print('DYNAMIC_JOB_COMPLETE',name(t),flush=True)

def schedule(tasks,workers,min_free):
    import psutil
    from run_paper_lastmile import acquire_lock
    lock=acquire_lock(RUN/'scheduler.lock');active=[];pending=[];completed=0
    RUN.joinpath('jobs').mkdir(parents=True,exist_ok=True)
    if (RUN/'status.json').exists():
        for old in read(RUN/'status.json').get('active',[]):
            try:
                proc=psutil.Process(old['pid'])
                if proc.create_time()==old['created'] and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):raise RuntimeError('previous child still alive; inspect PID '+str(proc.pid))
            except psutil.NoSuchProcess:pass
    for t in tasks:
        if path_for(t).exists():validate(t,read(path_for(t)));completed+=1
        else:pending.append(t)
    try:
        while pending or active:
            errors=[]
            for item in list(active):
                code=item['proc'].poll()
                if code is None:continue
                item['log'].close();active.remove(item)
                if code!=0:errors.append(name(item['task']))
                else:validate(item['task'],read(path_for(item['task'])));completed+=1
            if errors:raise RuntimeError('workers failed; remaining children will be stopped: '+','.join(errors))
            while pending and len(active)<workers and psutil.virtual_memory().available>=min_free*2**30:
                t=pending.pop(0);log=(RUN/'jobs'/(name(t)+'.log')).open('a',encoding='utf-8')
                proc=subprocess.Popen([sys.executable,'-u',__file__,'job','--task-json',json.dumps(t)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(task=t,proc=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            write(RUN/'status.json',dict(status='running',completed=completed,total=len(tasks),active=[dict(task=i['task'],pid=i['proc'].pid,created=i['created']) for i in active],available_gib=psutil.virtual_memory().available/2**30,updated_at=time.time()))
            time.sleep(2)
    except BaseException as error:
        for i in active:
            if i['proc'].poll() is None:i['proc'].terminate()
            i['proc'].wait();i['log'].close()
        write(RUN/'status.json',dict(status='failed',error=repr(error),completed=completed,total=len(tasks),active=[],updated_at=time.time()));raise
    finally:lock.close()
    write(RUN/'status.json',dict(status='complete_verified',completed=completed,total=len(tasks),active=[],updated_at=time.time()))

def selection():
    p=locked();scores={};hashes={}
    for t in p['development_tasks']:
        d=validate(t,read(path_for(t)));hashes[path_for(t).relative_to(REPO).as_posix()]=sha(path_for(t))
        if t.get('arm','').startswith('predictive_'):scores.setdefault(t['arm'],[]).append(d['means']['loss'])
    mean={k:sum(v)/len(v) for k,v in scores.items()}
    if any(len(v)!=4 for v in scores.values()) or len(mean)!=6:raise ValueError('incomplete development grid')
    selected=min(mean,key=lambda k:(mean[k],int(k.split('_')[-1])))
    immutable(RUN/'selection.json',dict(status='development_selection_frozen_before_fresh_generation',protocol_sha256=sha(RUN/'protocol.json'),selected=selected,setting=GRID[int(selected.split('_')[-1])],development_means=mean,all_development_result_sha256=hashes))
    print('PREDICTIVE_SETTING_LOCKED',selected,flush=True)

def generate():
    p=locked();s=read(RUN/'selection.json');check_hashes(s['all_development_result_sha256'])
    if s['protocol_sha256']!=sha(RUN/'protocol.json'):raise ValueError('selection protocol differs')
    if (RUN/'cohort.json').exists():cohort();return
    if (RUN/'generation_started.json').exists() or (REPO/SCENARIOS).exists():raise ValueError('partial generation preserved; inspect before resume')
    if any((REPO/'smart_buildings/buildings'/f'building_{n}.yaml').exists() for n in range(SEED,SEED+120)):raise ValueError('seed range already exposed')
    write(RUN/'generation_started.json',dict(selection_sha256=sha(RUN/'selection.json'),protocol_sha256=sha(RUN/'protocol.json')))
    from hvaclab.holdout import build_valid_set
    if not (REPO/SCENARIOS).resolve().is_relative_to(REPO/'smart_buildings'):raise ValueError('unsafe generator root')
    bs=build_valid_set(SEED,8,WEATHER,SCENARIOS,max_attempts=120);inputs={}
    tasks=[dict(kind='fresh',building=b,weather=w,arm=a,steps=8640) for b in bs for w in WEATHER for a in p['fresh']['arms']]
    for b in bs:
        files=list((REPO/SCENARIOS/b).rglob('*'))+[REPO/'smart_buildings/buildings'/(b+'.yaml')]
        for f in files:
            if f.is_file():inputs[f.relative_to(REPO).as_posix()]=sha(f)
    write(RUN/'cohort.json',dict(buildings=bs,tasks=tasks,input_sha256=inputs,protocol_sha256=sha(RUN/'protocol.json'),selection_sha256=sha(RUN/'selection.json')))
    print('DYNAMIC_FRESH64_GENERATED',flush=True)

def review():
    import numpy as np
    p=locked();c=cohort();records={}
    for t in c['tasks']:records[t['building'],t['weather'],t['arm']]=validate(t,read(path_for(t)))
    comparisons={}
    for a,b in [('full','selected_predictive'),('reserve_only','selected_predictive'),('V10','selected_predictive'),('full','V10'),('reserve_only','V10'),('reserve_only','full')]:
        x=[];y=[];bad=0;total=0;deltas=[];metrics={}
        for building in c['buildings']:
            xx=[];yy=[]
            for w in WEATHER:
                ref=records[building,w,b];candidate=records[building,w,a]
                xx.append(ref['means']['loss']);yy.append(candidate['means']['loss'])
                if set(ref['morning'])!=set(candidate['morning']):raise ValueError('morning exposure dates differ')
                for day,m in ref['morning'].items():
                    other=candidate['morning'][day]
                    if m['steps']!=other['steps'] or m['first_occupied_epoch']!=other['first_occupied_epoch']:raise ValueError('morning exposure differs')
                    value=-.6*m['prod_regret']/m['steps'];new=-.6*other['prod_regret']/other['steps'];bad+=int(new>value+max(1e-6,.001*abs(value)));total+=1
                    deltas.append(new-value)
            x.append(np.mean(xx));y.append(np.mean(yy))
        x=np.array(x);y=np.array(y);rng=np.random.default_rng(731);indices=rng.integers(0,len(x),size=(10000,len(x)))
        effects=100*(y[indices].mean(1)/x[indices].mean(1)-1)
        for category in ('means','tail'):
            keys=records[c['buildings'][0],WEATHER[0],a][category]
            metrics[category]={m:dict(reference=float(np.mean([records[bb,w,b][category][m] for bb in c['buildings'] for w in WEATHER])),candidate=float(np.mean([records[bb,w,a][category][m] for bb in c['buildings'] for w in WEATHER]))) for m in keys}
        comparisons[a+'_vs_'+b]=dict(change_pct=float(100*(y.mean()/x.mean()-1)),ci95=np.quantile(effects,[.025,.975]).tolist(),morning_regressions=bad,mornings=total,morning_signed_mean=float(np.mean(deltas)),morning_signed_quantiles=np.quantile(deltas,[0,.5,.95,1]).tolist(),all_metrics=metrics,primary=(a,b)==('full','selected_predictive'))
    mechanisms={name(t):validate(t,read(path_for(t))) for t in p['development_tasks'] if t['kind']=='mechanism'}
    state_effects={}
    for k,d in mechanisms.items():
        arms=d['arms'];morning={arm:{day:-.6*m['prod_regret']/m['steps'] for day,m in row['morning'].items()} for arm,row in arms.items() if arm!='sham'}
        state_effects[k]=dict(contrast_loss_vs_000={arm:row['loss']-arms['000']['loss'] for arm,row in arms.items() if arm!='sham'},contrast_comfort_vs_000={arm:row['comfort']-arms['000']['comfort'] for arm,row in arms.items() if arm!='sham'},morning_by_arm=morning,initial_grid_difference_K=d['donor_recipient_grid_difference_K'],initial_mass_difference_K=d['donor_recipient_mass_difference_K'],scope=p['mechanism']['limits'])
    runtime={a:[records[bb,w,a]['telemetry'] for bb in c['buildings'] for w in WEATHER] for a in p['fresh']['arms']}
    write(RUN/'verified_review.json',dict(status='complete_verified',comparisons=comparisons,mechanism_effects=state_effects,runtime=runtime,protocol_sha256=sha(RUN/'protocol.json'),selection_sha256=sha(RUN/'selection.json'),cohort_sha256=sha(RUN/'cohort.json'),scope=p['fresh']['scope'],notebook_exported=False))
    print('DYNAMIC_REVIEW_COMPLETE',flush=True)

def collect(output):
    review();files=sorted(p for p in RUN.rglob('*') if p.is_file() and p.suffix in ('.json','.log'))
    if output.exists():raise FileExistsError('preserve existing result bundle')
    manifest={p.relative_to(REPO).as_posix():sha(p) for p in files}
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(REPO).as_posix())
        z.writestr('manifest.json',json.dumps(dict(files_sha256=manifest),indent=2))
    with zipfile.ZipFile(output) as z:
        for n,h in manifest.items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('collected hash differs')
    print('DYNAMIC_RESULTS_BUNDLE_VERIFIED',sha(output),str(output),flush=True)

def main():
    os.chdir(REPO);sys.path[:0]=[str(REPO),str(REPO/'reports/scripts')]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['plan','smoke','development','select','generate','fresh','review','collect','job']);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--min-free-gib',type=float,default=8);parser.add_argument('--task-json');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 1<=args.workers<=4 or args.min_free_gib<1.25:raise ValueError('invalid resource limits')
    if args.stage=='plan':plan();return
    p=locked()
    if args.stage=='job':job(json.loads(args.task_json))
    elif args.stage in ('smoke','development','fresh'):
        if args.stage!='smoke':
            for t in p['smoke_tasks']:validate(t,read(path_for(t)))
        tasks=p['smoke_tasks'] if args.stage=='smoke' else p['development_tasks'] if args.stage=='development' else cohort()['tasks']
        schedule(tasks,args.workers,args.min_free_gib)
    elif args.stage=='select':selection()
    elif args.stage=='generate':generate()
    elif args.stage=='review':review()
    elif args.stage=='collect':collect(args.output.resolve())
if __name__=='__main__':main()

"""Locked latency stress, same-state factorial and reserve tradeoff; private results."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

RUN=Path('experiments/runs/paper_robustness_20261108')
PLAN=Path('reports/paper_submission/generated/robustness/plan.json')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(p)
def key(t):return '__'.join(str(t[k]) for k in ('kind','building','weather','policy','delay_steps'))
def controller_diagnostics(policy):
    """Telemetry is optional on inherited V10; do not synthesize zero counters."""
    report=getattr(policy,'hold_report',None)
    if not callable(report):return {}
    result=report()
    if not isinstance(result,dict):raise TypeError('controller diagnostics must be a mapping')
    return result
def check_sources(repo,plan):
    for n,h in {**plan['frozen_source_sha256'],**plan['input_sha256'],**plan['code_sha256']}.items():
        p=(repo/n).resolve()
        if not p.is_relative_to(repo) or sha(p)!=h:raise ValueError('locked source/input differs: '+n)
    original=repo/'experiments/runs/paper_confirmation_20261106'
    if sha(original/'protocol.json')!=plan['original_protocol_sha256'] or sha(original/'cohort.json')!=plan['cohort_sha256']:raise ValueError('original study identity differs')

def make_policy(meta,spec,plan,arm):
    from smart_buildings import evaluate as ev
    from hvaclab.pipeline_entry import register
    from hvaclab.registry import resolve_policy,_VARIANTS
    from hvaclab.zone_reserve_policy import ZoneReservePolicy
    from paper_robustness_tools import policy_beta
    register()
    if dict(_VARIANTS['damper12_mid'][1])!=plan['v10_parameters']:raise ValueError('reference parameters differ')
    if arm=='V10':return ev.initialize_policy(resolve_policy('damper12_mid'),meta,spec)
    return ZoneReservePolicy(meta,spec,**plan['v10_parameters'],flow_equivalent=True,cooling_lift=True,
        project_lift=True,comfort_guard=False,reserve_fraction=policy_beta(arm))

def valid_full(result,task,plan,ph,trace=None):
    from paper_robustness_tools import validate_physics,tail_metrics
    if result.get('status')!='complete_verified' or result['task']!=task or result['plan_sha256']!=ph:raise ValueError('wrong/short job')
    n=task['steps'];s=result['sums']
    if s['steps']!=n or any(not math.isfinite(s[k]) for k in ('reward','comfort','energy','carbon')):raise ValueError('nonfinite/short sums')
    if any(s[k]<-1e-12 for k in ('comfort','energy','carbon')):raise ValueError('negative penalty')
    if not math.isclose(-s['reward']/n,(s['comfort']+s['energy']+s['carbon'])/n,rel_tol=1e-8,abs_tol=1e-9):raise ValueError('reward decomposition differs')
    for m in ('loss','comfort','energy','carbon'):
        x=-s['reward']/n if m=='loss' else s[m]/n
        if not math.isclose(x,result['means'][m],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('mean differs')
    expected=n if task['delay_steps']==0 or task['policy']=='V10' else 0
    if result['shadow_action_parity_steps']!=expected:raise ValueError('shadow parity incomplete')
    if result['delay']['steps']!=task['delay_steps'] or result['delay']['calls']!=n:raise ValueError('delay lifecycle differs')
    validate_physics(result['allocation_audit'])
    if not result['morning_comfort'] or any(not 1<=x['steps']<=24 for x in result['morning_comfort'].values()):raise ValueError('morning records invalid')
    ref=plan['references'].get('/'.join((task['kind'],task['building'],task['weather'],task['policy']))) if task['delay_steps']==0 else None
    if ref:
        for m,v in ref['means'].items():
            if not math.isclose(v,result['means'][m],rel_tol=1e-9,abs_tol=1e-10):raise ValueError('zero-delay reference did not reproduce '+m)
    if trace is not None:
        if len(trace)!=n:raise ValueError('short trace')
        for i,row in enumerate(trace):
            if row[0]!=result['initial_epoch']+(i+1)*300:raise ValueError('scored clock differs')
            if any(not math.isfinite(x) for x in row[1:5]):raise ValueError('nonfinite trace')
        for j,m in enumerate(('reward','comfort','energy','carbon'),start=1):
            if not math.isclose(sum(row[j] for row in trace),s[m],rel_tol=1e-12,abs_tol=1e-10):raise ValueError('trace sum differs')
        tail=tail_metrics([row[2] for row in trace if row[5]])
        for k,v in tail.items():
            if not math.isclose(v,result['occupied_tail'][k],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('tail differs')

def run_job(repo,descriptor):
    import numpy as np
    from smart_buildings import evaluate as ev
    from hvaclab.offhours_hold_worker import MorningAccumulator
    from paper_robustness_tools import TemperatureDelay,temperature_indices,PhysicalAllocationAudit,tail_metrics
    plan=read(repo/PLAN);check_sources(repo,plan);ph=sha(repo/PLAN)
    job=read(descriptor);t=job['task'];out=Path(job['result_path']).resolve()
    allowed=plan['smoke_tasks']+plan['stress_tasks']+plan['tradeoff_tasks']
    if t not in allowed or job['plan_sha256']!=ph or not out.is_relative_to(repo/RUN):raise ValueError('invalid descriptor')
    if out.exists():valid_full(read(out),t,plan,ph);return
    folder=repo/(plan['smoke_scenarios'] if t['kind']=='smoke' else plan['scenarios'])/t['building']/t['weather']
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    policy=make_policy(meta,spec,plan,t['policy'])
    shadow=make_policy(meta,spec,plan,t['policy']) if t['delay_steps']==0 or t['policy']=='V10' else None
    delay=TemperatureDelay(temperature_indices(policy),t['delay_steps']);audit=PhysicalAllocationAudit(env)
    morning=MorningAccumulator(meta['time_zone'],simulation_clock_naive=env.current_simulation_timestamp.tz is None)
    obs,_=env.reset();initial=env.current_simulation_timestamp.value/1e9
    sums=dict(steps=0,reward=0.,comfort=0.,energy=0.,carbon=0.);rows=[];parity=0;started=time.monotonic()
    for i in range(t['steps']):
        processed=delay.apply(obs);action=ev.validate_action(policy.get_action(processed),spec)
        if shadow is not None:
            expected=ev.validate_action(shadow.get_action(obs if t['delay_steps']==0 else processed),spec)
            if any(not np.array_equal(action[k],expected[k]) for k in action):raise ValueError('observation wrapper/shadow mismatch')
            parity+=1
        audit.capture(policy);obs,reward,end,truncated,_=env.step(action);audit.observe(policy)
        info,response=env.get_reward_info_and_response();epoch=info.start_timestamp.seconds+info.start_timestamp.nanos/1e9
        if epoch!=initial+(i+1)*300:raise ValueError('post-step scorer clock differs')
        values=(float(reward),-.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),.2*float(response.normalized_carbon_emission))
        if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite reward')
        for k,v in zip(('reward','comfort','energy','carbon'),values):sums[k]+=v
        sums['steps']+=1;morning.add(epoch,response)
        rows.append([epoch,*values,bool(response.total_occupancy>0)])
        if (i+1)%288==0:print('HEARTBEAT',i+1,'/',t['steps'],flush=True)
        if (end or truncated) and i+1<t['steps']:raise ValueError('early episode termination')
    n=t['steps'];trace=out.with_suffix('.trace.json');write(trace,rows)
    result=dict(status='complete_verified',task=t,plan_sha256=ph,initial_epoch=initial,sums=sums,
        means=dict(loss=-sums['reward']/n,comfort=sums['comfort']/n,energy=sums['energy']/n,carbon=sums['carbon']/n),
        morning_comfort=morning.days,occupied_tail=tail_metrics([r[2] for r in rows if r[5]]),trace_sha256=sha(trace),
        shadow_action_parity_steps=parity,delay=dict(steps=delay.steps,calls=delay.calls,zone_channels=len(delay.indices),startup='repeat first available room-temperature reading; no future data'),
        allocation_audit=audit.report,diagnostics=controller_diagnostics(policy),
        diagnostics_available=callable(getattr(policy,'hold_report',None)),seconds=time.monotonic()-started,
        scope='Additional observation-temperature latency on reused scenarios; public clock/occupancy unchanged, simulator unmodified. Not an organizer score.')
    valid_full(result,t,plan,ph,rows);write(out,result);print('ROBUSTNESS_JOB_VERIFIED',key(t),flush=True)

def validate_factorial(folder,plan,ph):
    from paper_robustness_tools import interaction,validate_physics
    d=read(folder/'result.json');protocol=read(folder/'protocol.json');case=plan['factorial_cases'][folder.name]
    if d['status']!='matched_state_factorial_verified' or d['sham_exact_steps']!=144 or d['reference_morning_reproduced'] is not True:raise ValueError('factorial gate failed')
    if d['protocol_sha256']!=sha(folder/'protocol.json') or protocol['selection_plan_sha256']!=ph or protocol['script_sha256']!=plan['factorial_worker_sha256']:raise ValueError('factorial identity differs')
    if read(folder/'sham.json')!=read(folder/'p1r1.json'):raise ValueError('factorial sham differs')
    for arm in ('p0r0','p0r1','p1r0','p1r1'):
        rows=read(folder/(arm+'.json'))
        if len(rows)!=144:raise ValueError('short branch')
        for i,r in enumerate(rows):
            if r['step']!=i or r['epoch']!=case['branch_epoch']+i*300:raise ValueError('branch clock differs')
            if any(not math.isfinite(r[k]) for k in ('reward','comfort','energy','carbon')):raise ValueError('nonfinite branch')
            if not math.isclose(-r['reward'],r['comfort']+r['energy']+r['carbon'],rel_tol=1e-6,abs_tol=1e-8):raise ValueError('branch reward differs')
            if r['projection_enabled']!=arm.startswith('p1') or r['reserve_fraction']!=(.2 if arm.endswith('r1') else 0.):raise ValueError('factorial flags drifted')
        metrics=dict(morning_comfort=statistics.mean(r['comfort'] for r in rows[:24]),loss_12h=-statistics.mean(r['reward'] for r in rows),comfort_12h=statistics.mean(r['comfort'] for r in rows))
        for m,v in metrics.items():
            if not math.isclose(v,d['metrics'][arm][m],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('branch mean differs')
        validate_physics(d['physical_audit'][arm])
        if arm.startswith('p0') and d['activity'][arm]['projected_zone_steps']!=0:raise ValueError('projection-off arm active')
        if arm.endswith('r0') and d['activity'][arm]['reserve_zone_steps']!=0:raise ValueError('reserve-off arm active')
    validate_physics(d['physical_audit']['sham'])
    for m in ('morning_comfort','loss_12h','comfort_12h'):
        if not math.isclose(interaction({a:v[m] for a,v in d['metrics'].items()}),d['factorial_interaction'][m],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('interaction differs')
    if not math.isclose(d['metrics']['p1r1']['morning_comfort'],case['reference_morning_comfort'],rel_tol=0,abs_tol=1e-9):raise ValueError('original branch morning differs')
    return d

def morning_compare(x,y):
    if set(x)!=set(y):raise ValueError('morning dates differ')
    failed=[]
    for day,a in x.items():
        b=y[day]
        if a['steps']!=b['steps'] or a['first_occupied_epoch']!=b['first_occupied_epoch']:raise ValueError('morning exposure differs')
        base=-.6*a['prod_regret']/a['steps'];cand=-.6*b['prod_regret']/b['steps']
        if cand>base+max(1e-6,.001*abs(base)):failed.append(dict(day=day,reference=base,candidate=cand))
    return dict(days=len(x),failed=failed)

def review(repo,plan):
    root=repo/RUN;ph=sha(repo/PLAN);records={}
    for t in plan['stress_tasks']+plan['tradeoff_tasks']:
        p=root/'jobs'/(key(t)+'.result.json');d=read(p);trace=p.with_suffix('.trace.json')
        if sha(trace)!=d['trace_sha256']:raise ValueError('trace hash differs')
        valid_full(d,t,plan,ph,read(trace));records[t['building'],t['weather'],t['policy'],t['delay_steps']]=d
    stress={}
    for lag in (0,1,2):
        pairs=[]
        for b in plan['buildings']:
            for w in plan['weather']:
                v=records[b,w,'V10',lag];r=records[b,w,'reserve20',lag]
                delta={a:{m:records[b,w,a,lag]['means'][m]-records[b,w,a,0]['means'][m] for m in ('loss','comfort','energy','carbon')} for a in ('V10','reserve20')}
                pairs.append(dict(building=b,weather=w,v10=v['means'],reserve20=r['means'],degradation=delta,
                    loss_degradation_interaction=delta['reserve20']['loss']-delta['V10']['loss'],morning=morning_compare(v['morning_comfort'],r['morning_comfort']),
                    tail={a:records[b,w,a,lag]['occupied_tail'] for a in ('V10','reserve20')}))
        by_building={b:statistics.mean(p['loss_degradation_interaction'] for p in pairs if p['building']==b) for b in plan['buildings']}
        stress[str(lag)]=dict(cases=pairs,loss_degradation_interaction_mean=statistics.mean(by_building.values()),per_building=by_building)
    factorial={c:validate_factorial(root/'factorial'/c,plan,ph) for c in plan['factorial_cases']}
    tradeoff={}
    for arm in ('V10','reserve00','reserve05','reserve10','reserve20'):
        cases=[records[b,w,arm,0] for b in plan['buildings'] for w in plan['weather']]
        tradeoff[arm]=dict(means={m:statistics.mean(d['means'][m] for d in cases) for m in ('loss','comfort','energy','carbon')},
            worst5_mean=statistics.mean(d['occupied_tail']['worst5_mean'] for d in cases),
            failed_mornings=sum(len(morning_compare(records[d['task']['building'],d['task']['weather'],'V10',0]['morning_comfort'],d['morning_comfort'])['failed']) for d in cases))
    report=dict(status='robustness_all_stages_complete_verified',plan_sha256=ph,stress=stress,factorial=factorial,tradeoff=tradeoff,
        primary='Additional10minute latency degradation interaction in total loss; four building means, descriptive range, no iid scenario/morning inference.',
        scope=plan['scope'],notebook_exported=False)
    write(root/'verified_review.json',report);print('ROBUSTNESS_ALL_STAGES_COMPLETE_VERIFIED',flush=True)

def item_valid(item,repo,plan):
    if item['kind']=='factorial':return validate_factorial(item['result'].parent,plan,sha(repo/PLAN))
    d=read(item['result']);p=item['result'].with_suffix('.trace.json')
    if sha(p)!=d['trace_sha256']:raise ValueError('trace differs')
    valid_full(d,item['task'],plan,sha(repo/PLAN),read(p));return d

def schedule(repo,plan,tasks,workers,min_free,previous_completed=0):
    import psutil
    root=repo/RUN;items=[]
    for t in tasks:
        if t.get('kind')=='factorial':
            items.append(dict(kind='factorial',key=t['case'],result=root/'factorial'/t['case']/'result.json'))
        else:
            result=root/'jobs'/(key(t)+'.result.json');descriptor=result.with_suffix('.job.json')
            payload=dict(task=t,result_path=str(result),plan_sha256=sha(repo/PLAN))
            if descriptor.exists() and read(descriptor)!=payload:raise ValueError('descriptor differs')
            if not descriptor.exists():write(descriptor,payload)
            items.append(dict(kind=t['kind'],key=key(t),task=t,result=result,descriptor=descriptor))
    done=previous_completed;queue=[];active=[]
    for item in items:
        if item['result'].exists():item_valid(item,repo,plan);done+=1
        else:queue.append(item)
    try:
        while queue or active:
            for item in list(active):
                code=item['process'].poll()
                if code is None:continue
                item['log'].close();active.remove(item)
                if code!=0:raise RuntimeError('worker failed: '+item['key'])
                item_valid(item,repo,plan);done+=1;print('JOB_COMPLETE',done,'/84',item['key'],flush=True)
            available=psutil.virtual_memory().available/2**30
            if queue and len(active)<workers and available>=min_free:
                item=queue.pop(0);log=(root/(item['key']+'.log')).open('a')
                if item['kind']=='factorial':
                    cmd=[sys.executable,'-u','reports/scripts/factorial_projection_reserve.py','--case',item['key'],'--plan',str(repo/PLAN),'--output',str(item['result'].parent)]
                else:cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--job',str(item['descriptor'])]
                proc=subprocess.Popen(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(item,process=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            write(root/'status.json',dict(status='running' if active else 'waiting_for_memory' if queue else 'stage_complete',completed=done,total=84,
                active=[dict(pid=x['process'].pid,created=x['created'],kind=x['kind'],key=x['key']) for x in active],available_gib=available,
                updated_at=datetime.now(timezone.utc).isoformat(),plan_sha256=sha(repo/PLAN)))
            if queue or active:time.sleep(3)
    except BaseException as error:
        write(root/'status.json',dict(status='failed',completed=done,total=84,error=repr(error),plan_sha256=sha(repo/PLAN),
            active=[dict(pid=x['process'].pid,created=x['created'],key=x['key']) for x in active]))
        raise
    return done

def collect(repo,output):
    import zipfile
    root=repo/RUN;report=read(root/'verified_review.json');plan=repo/PLAN
    if report['status']!='robustness_all_stages_complete_verified' or report['plan_sha256']!=sha(plan):raise ValueError('incomplete study')
    if output.exists():raise FileExistsError('preserve previous result bundle')
    files={p.relative_to(repo).as_posix():p for p in root.rglob('*.json')};files[PLAN.as_posix()]=plan
    manifest=dict(scope='private_reused_scenario_robustness_and_mechanism',files_sha256={n:sha(p) for n,p in files.items()})
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(output) as z:
        for n,h in manifest['files_sha256'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('bundle hash differs')
    print('ROBUSTNESS_RESULTS_BUNDLE_VERIFIED',len(files),'files; SHA256',sha(output),str(output))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    p.add_argument('--min-free-gib',type=float,default=8.);p.add_argument('--job',type=Path)
    p.add_argument('--collect',type=Path);p.add_argument('--review',action='store_true')
    a=p.parse_args();repo=Path(__file__).resolve().parents[2];os.chdir(repo);sys.path[:0]=[str(repo),str(Path(__file__).resolve().parent)]
    plan=read(repo/PLAN);check_sources(repo,plan)
    if a.job:run_job(repo,a.job.resolve());return
    if a.collect:collect(repo,a.collect.resolve());return
    if a.review:review(repo,plan);return
    import psutil
    if not math.isfinite(a.min_free_gib) or a.min_free_gib<2:raise ValueError('invalid memory floor')
    root=repo/RUN;root.mkdir(parents=True,exist_ok=True);status=root/'status.json'
    if status.exists():
        for x in read(status).get('active',[]):
            try:
                proc=psutil.Process(x['pid'])
                if proc.create_time()==x['created'] and proc.is_running() and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):raise RuntimeError('previous worker is still alive')
            except psutil.NoSuchProcess:pass
    try:
        schedule(repo,plan,plan['smoke_tasks'],min(a.workers,4),a.min_free_gib)
        for t in plan['smoke_tasks']:
            d=read(root/'jobs'/(key(t)+'.result.json'))
            if t['policy']=='reserve20' and (d['allocation_audit']['checked_zone_steps']<=0 or d['diagnostics']['reserve_zone_steps']<=0):raise ValueError('integration did not exercise reserve allocation')
        print('FOUR_SMOKES_PASS_ACTIVE_ALLOCATION; starting stress/factorial, then tradeoff queue',flush=True)
        combined=[];factor=[dict(kind='factorial',case=c) for c in plan['factorial_cases']]
        for i,t in enumerate(plan['stress_tasks']):
            if i<len(factor):combined.append(factor[i])
            combined.append(t)
        combined+=plan['tradeoff_tasks']
        schedule(repo,plan,combined,a.workers,a.min_free_gib,previous_completed=4)
        check_sources(repo,plan);review(repo,plan)
        write(status,dict(status='complete_verified',completed=84,total=84,active=[],plan_sha256=sha(repo/PLAN)))
    except BaseException as error:
        state=read(status) if status.exists() else dict(completed=0,total=84,active=[])
        state.update(status='failed',error=repr(error));write(status,state);raise

if __name__=='__main__':main()

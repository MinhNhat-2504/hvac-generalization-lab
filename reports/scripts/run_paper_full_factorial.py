"""Full-horizon projection/reserve factorial plus V10, with non-intervening meters."""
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

RUN=Path('experiments/runs/paper_full_factorial_20261109')
PLAN=Path('reports/paper_submission/generated/full_factorial/plan.json')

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
    from paper_full_mechanism import make_controller
    return make_controller(meta,spec,plan['v10_parameters'],arm)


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
    from paper_full_mechanism import PhysicalMechanismObserver, summarize_mechanism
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
    obs,_=env.reset();observer=PhysicalMechanismObserver(env,policy);initial=env.current_simulation_timestamp.value/1e9
    sums=dict(steps=0,reward=0.,comfort=0.,energy=0.,carbon=0.);rows=[];parity=0;started=time.monotonic()
    try:
        for i in range(t['steps']):
            processed=delay.apply(obs);action=ev.validate_action(policy.get_action(processed),spec)
            if shadow is not None:
                expected=ev.validate_action(shadow.get_action(obs if t['delay_steps']==0 else processed),spec)
                if any(not np.array_equal(action[k],expected[k]) for k in action):raise ValueError('observation wrapper/shadow mismatch')
                parity+=1
            observer.capture(action,obs=obs);audit.capture(policy);obs,reward,end,truncated,_=env.step(action);audit.observe(policy)
            info,response=env.get_reward_info_and_response();observer.observe(info,response);epoch=info.start_timestamp.seconds+info.start_timestamp.nanos/1e9
            if epoch!=initial+(i+1)*300:raise ValueError('post-step scorer clock differs')
            values=(float(reward),-.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),.2*float(response.normalized_carbon_emission))
            if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite reward')
            for k,v in zip(('reward','comfort','energy','carbon'),values):sums[k]+=v
            sums['steps']+=1;morning.add(epoch,response)
            rows.append([epoch,*values,bool(response.total_occupancy>0)])
            if (i+1)%288==0:print('HEARTBEAT',i+1,'/',t['steps'],flush=True)
            if (end or truncated) and i+1<t['steps']:raise ValueError('early episode termination')
    except BaseException:
        observer.close()
        raise
    n=t['steps'];trace=out.with_suffix('.trace.json');write(trace,rows)
    mechanism=out.with_suffix('.mechanism.json');summary=observer.report();write(mechanism,observer.series)
    result=dict(status='complete_verified',task=t,plan_sha256=ph,initial_epoch=initial,sums=sums,
        means=dict(loss=-sums['reward']/n,comfort=sums['comfort']/n,energy=sums['energy']/n,carbon=sums['carbon']/n),
        mechanism_summary=summary,mechanism_sha256=sha(mechanism),morning_comfort=morning.days,occupied_tail=tail_metrics([r[2] for r in rows if r[5]]),trace_sha256=sha(trace),
        shadow_action_parity_steps=parity,delay=dict(steps=delay.steps,calls=delay.calls,zone_channels=len(delay.indices),startup='repeat first available room-temperature reading; no future data'),
        allocation_audit=audit.report,diagnostics=controller_diagnostics(policy),
        diagnostics_available=callable(getattr(policy,'hold_report',None)),seconds=time.monotonic()-started,
        scope='Full-trajectory projection x reserve on reused development cases; scorer physical power observation only. Not independent validation or organizer score.')
    valid_full(result,t,plan,ph,rows);write(out,result);print('ROBUSTNESS_JOB_VERIFIED',key(t),flush=True)

def review(repo,plan):
    from paper_full_mechanism import summarize_mechanism
    root=repo/RUN;ph=sha(repo/PLAN);records={}
    for t in plan['stress_tasks']:
        item=dict(kind=t['kind'],task=t,result=root/'jobs'/(key(t)+'.result.json'))
        d=item_valid(item,repo,plan);records[t['building'],t['weather'],t['policy']]=d
    comparisons={}
    for candidate,reference in [('static','V10'),('projection_only','static'),('reserve_only','static'),('full','projection_only'),('full','reserve_only'),('reserve_only','V10'),('full','V10')]:
        cases=[]
        for b in plan['buildings']:
            for w in plan['weather']:
                x=records[b,w,reference];y=records[b,w,candidate]
                cases.append(dict(building=b,weather=w,delta={m:y['means'][m]-x['means'][m] for m in x['means']},
                    morning=morning_compare(x['morning_comfort'],y['morning_comfort']),
                    mechanism_delta={k:y['mechanism_summary']['metered_Wh'][k]-x['mechanism_summary']['metered_Wh'][k] for k in x['mechanism_summary']['metered_Wh']}))
        comparisons[candidate+'_vs_'+reference]=cases
    factorial=[]
    for b in plan['buildings']:
        for w in plan['weather']:
            factorial.append(dict(building=b,weather=w,interaction={m:records[b,w,'full']['means'][m]-records[b,w,'projection_only']['means'][m]-records[b,w,'reserve_only']['means'][m]+records[b,w,'static']['means'][m] for m in ('loss','comfort','energy','carbon')}))
    report=dict(status='complete_verified',plan_sha256=ph,comparisons=comparisons,factorial=factorial,
        means={a:{m:statistics.mean(d['means'][m] for (b,w,arm),d in records.items() if arm==a) for m in ('loss','comfort','energy','carbon')} for a in plan['arms']},
        scope=plan['scope'],notebook_exported=False)
    write(root/'verified_review.json',report);print('FULL_FACTORIAL_40_COMPLETE_VERIFIED',flush=True)

def item_valid(item,repo,plan):
    d=read(item['result']);p=item['result'].with_suffix('.trace.json')
    if sha(p)!=d['trace_sha256']:raise ValueError('trace differs')
    valid_full(d,item['task'],plan,sha(repo/PLAN),read(p))
    from paper_full_mechanism import summarize_mechanism
    telemetry=item['result'].with_suffix('.mechanism.json')
    if sha(telemetry)!=d['mechanism_sha256']:raise ValueError('mechanism trace hash differs')
    rows=read(telemetry)
    if len(rows)!=item['task']['steps'] or summarize_mechanism(rows)!=d['mechanism_summary']:raise ValueError('mechanism summary differs')
    scalar=read(p)
    for a,b in zip(rows,scalar):
        if a['epoch']!=b[0] or a['weighted_energy']!=b[3]:raise ValueError('mechanism/scalar alignment differs')
    if not math.isclose(d['mechanism_summary']['weighted_energy_sum'],d['sums']['energy'],rel_tol=1e-12,abs_tol=1e-10):raise ValueError('energy reconciliation differs')
    return d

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
                item_valid(item,repo,plan);done+=1;print('JOB_COMPLETE',done,'/45',item['key'],flush=True)
            available=psutil.virtual_memory().available/2**30
            if queue and len(active)<workers and available>=min_free:
                item=queue.pop(0);log=(root/(item['key']+'.log')).open('a')
                if item['kind']=='factorial':
                    cmd=[sys.executable,'-u','reports/scripts/factorial_projection_reserve.py','--case',item['key'],'--plan',str(repo/PLAN),'--output',str(item['result'].parent)]
                else:cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--job',str(item['descriptor'])]
                proc=subprocess.Popen(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(item,process=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            write(root/'status.json',dict(status='running' if active else 'waiting_for_memory' if queue else 'stage_complete',completed=done,total=45,
                active=[dict(pid=x['process'].pid,created=x['created'],kind=x['kind'],key=x['key']) for x in active],available_gib=available,
                updated_at=datetime.now(timezone.utc).isoformat(),plan_sha256=sha(repo/PLAN)))
            if queue or active:time.sleep(3)
    except BaseException as error:
        write(root/'status.json',dict(status='failed',completed=done,total=45,error=repr(error),plan_sha256=sha(repo/PLAN),
            active=[dict(pid=x['process'].pid,created=x['created'],key=x['key']) for x in active]))
        raise
    return done

def collect(repo,output):
    import zipfile
    plan=repo/PLAN;review(repo,read(plan));root=repo/RUN;report=read(root/'verified_review.json')
    if report['status']!='complete_verified' or report['plan_sha256']!=sha(plan):raise ValueError('incomplete study')
    if output.exists():raise FileExistsError('preserve previous result bundle')
    files={p.relative_to(repo).as_posix():p for p in root.rglob('*.json')};files[PLAN.as_posix()]=plan
    manifest=dict(scope='private_full_trajectory_factorial_and_physical_mechanism',files_sha256={n:sha(p) for n,p in files.items()})
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(output) as z:
        for n,h in manifest['files_sha256'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('bundle hash differs')
    print('FULL_FACTORIAL_RESULTS_BUNDLE_VERIFIED',len(files),'files; SHA256',sha(output),str(output))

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
        schedule(repo,plan,plan['smoke_tasks'],min(a.workers,5),a.min_free_gib)
        for t in plan['smoke_tasks']:
            d=read(root/'jobs'/(key(t)+'.result.json'))
            if t['policy']!='V10' and d['allocation_audit']['checked_zone_steps']<=0:raise ValueError('smoke allocation inactive')
            if t['policy'] in ('reserve_only','full') and d['diagnostics'].get('reserve_zone_steps',0)<=0:raise ValueError('smoke reserve inactive')
            if t['policy'] in ('projection_only','full') and d['diagnostics'].get('projected_zone_steps',0)<=0:raise ValueError('smoke projection inactive')
        print('FIVE_ACTIVE_SMOKES_PASS; starting40full trajectories',flush=True)
        schedule(repo,plan,plan['stress_tasks'],a.workers,a.min_free_gib,previous_completed=5)
        check_sources(repo,plan);review(repo,plan)
        write(status,dict(status='complete_verified',completed=45,total=45,active=[],plan_sha256=sha(repo/PLAN)))
    except BaseException as error:
        state=read(status) if status.exists() else dict(completed=0,total=45,active=[])
        state.update(status='failed',error=repr(error));write(status,state);raise

if __name__=='__main__':main()

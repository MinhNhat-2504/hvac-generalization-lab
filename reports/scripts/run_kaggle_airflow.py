"""Isolated Kaggle airflow/SAT screen, full training/dev gates and notebook export.

Never edits paper-frozen code. At most four memory-gated workers. No upload.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
import argparse,ast,hashlib,json,math,subprocess,sys,time
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/runs/kaggle_airflow_20261113'
SETTINGS={
 'control':dict(flow_equivalent=False,cooling_lift=False,project_lift=False,reserve_fraction=0.),
 'flow_only':dict(flow_equivalent=True,cooling_lift=False,project_lift=False,reserve_fraction=0.),
 'static_reserve20':dict(flow_equivalent=True,cooling_lift=True,project_lift=False,reserve_fraction=.2),
 'projected_reserve20':dict(flow_equivalent=True,cooling_lift=True,project_lift=True,reserve_fraction=.2)}
EXTRA_SOURCES=('hvaclab/policies/offhours_hold.py','hvaclab/policies/flow_equivalent.py','hvaclab/policies/cooling_lift.py','hvaclab/policies/guarded_cooling_lift.py','hvaclab/zone_reserve_policy.py','reports/scripts/kaggle_airflow_policy.py')
MAX_WORKERS=4
MIN_FREE_GIB=8.

PAIRS=[('building_train_1','fairbanks_1'),('building_train_1','phoenix_5'),('building_9001','atlanta_4'),('building_9002','singapore_2')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def check(items):
    for n,h in items.items():
        if sha(REPO/n)!=h:raise ValueError('locked file differs '+n)
def task_key(t):return '__'.join(str(t[k]) for k in ('stage','building','weather','arm'))
def result_path(t):return ROOT/'jobs'/(task_key(t)+'.json')

def prepare():
    if (ROOT/'protocol.json').exists():return protocol()
    from hvaclab.pipeline_entry import register
    from hvaclab.registry import _VARIANTS
    register();frozen=read(REPO/'reports/paper_submission/generated/full_factorial/plan.json')['frozen_source_sha256'];check(frozen)
    basefile=REPO/'experiments/runs/damper_refinement/rollouts.json'
    rows=[r for r in read(basefile)['results'] if r['policy']=='damper12_mid']
    if len(rows)!=50 or len({(r['building'],r['weather']) for r in rows})!=50 or sum(r['building'].startswith('building_train_') for r in rows)!=30:raise ValueError('need complete V10 cache50')
    if any(r['error'] or r['steps']!=8640 or not math.isfinite(r['mean_reward']) for r in rows):raise ValueError('invalid V10 baseline cache')
    inputs={}
    for r in rows:
        base='smart_buildings/training_scenarios' if r['building'].startswith('building_train_') else 'smart_buildings/holdout_scenarios/dev'
        folder=REPO/base/r['building']/r['weather']
        for f in folder.iterdir():
            if f.is_file():inputs[f.relative_to(REPO).as_posix()]=sha(f)
    sources={n:sha(REPO/n) for n in ('reports/scripts/run_kaggle_airflow.py',*EXTRA_SOURCES,'reports/scripts/test_kaggle_airflow.py','reports/scripts/collect_kaggle_airflow_results.py','reports/scripts/run_paper_dynamic_study.py','reports/scripts/paper_full_mechanism.py','hvaclab/pipeline_entry.py','hvaclab/submission/experimental.py','hvaclab/submission/build.py')}
    p=dict(status='kaggle_only_locked',v10_parameters=_VARIANTS['damper12_mid'][1],settings=SETTINGS,pairs=PAIRS,source_sha256=sources,preserved_frozen_sha256=frozen,input_sha256=inputs,baseline_path=basefile.relative_to(REPO).as_posix(),baseline_sha256=sha(basefile),baseline_rows=rows,
           hypothesis='Public-input pressure/damper redistribution and colder SAT with static/projected20%reserve; inheritedV10 PI/hold unchanged. Reused paper/development evidence informed arms, not independent validation.',
           screen='All3settings+V10 on4reused4032step prefixes. Require >=2% mean loss improvement, mean comfort no worse1e-6, no case loss >5%; rank mean loss, key tie. Exposed development, not independent validation.',
           full='Best screen setting: all30training+20dev full8640 episodes. Two freshV10 controls must match cached monthly means before proceeding. >=1% lower mean loss independently in BOTHsplits, mean comfort no worse1e-6, no scenario loss >5%. Then finish all remaining48V10 morning references before packaging.',
           morning='Report all paired morning regressions with original first2h/tolerance. Nonzero morning failures are not hidden and no safety/comfort-dominance claim is made. Kaggle candidate selection differs from paper zero-morning packaging gate.',
           submission='No guaranteed public-score/top1 improvement. Standalone parity checked on every candidate observation. No notebook before both full gates and complete paired morning reporting; never auto upload.',
           resources=dict(max_workers=MAX_WORKERS,min_free_gib=MIN_FREE_GIB),resume='Atomic completed episodes only; interrupted episode restarts fromzero. Supervisor may retry a crashed coordinator3times, preserving completed evidence.')
    p['integration']='48-step disabled V10 parity plus864steps each of3active variants; require actual action changes and per-observation standalone parity. Four integration+16screen jobs, maximum100full episodes if all gates pass.'
    p['prior_exposure']='Four screen prefixes and allocation parameters already examined in paper/development. This is Kaggle engineering qualification, not independent confirmation. The submitted paper PDF/results stay frozen.'
    write(ROOT/'protocol.json',p);return p

def protocol():
    p=read(ROOT/'protocol.json');check(p['source_sha256']);check(p['preserved_frozen_sha256']);check(p['input_sha256'])
    if sha(REPO/p['baseline_path'])!=p['baseline_sha256']:raise ValueError('baseline cache changed')
    return p

def standalone(arm,p):
    from hvaclab.pipeline_entry import register,assemble
    register();source,_=assemble('damper12_mid');source=source[:source.rindex('\nEQUIVALENT_TO =')]
    for name in EXTRA_SOURCES:
        extra=(REPO/name).read_text(encoding='utf-8');lines=extra.splitlines(keepends=True)
        for node in ast.parse(extra).body:
            if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('hvaclab.'):
                for i in range(node.lineno-1,node.end_lineno):lines[i]=''
        source+='\n'+''.join(lines)
    source+=f"\nEQUIVALENT_TO = {arm!r}\nclass FinalPolicy(KaggleAirflowPolicy):\n    def __init__(self,building_meta_data,action_spec):\n        super().__init__(building_meta_data,action_spec,**{p['v10_parameters']!r},**{p['settings'][arm]!r})\n"
    compile(source,arm,'exec');return source

def validate(t,d):
    if d.get('status')!='complete_verified' or d['task']!=t or d['protocol_sha256']!=sha(ROOT/'protocol.json') or len(d['rows'])!=t['steps'] or d['parity_steps']!=t['steps']:raise ValueError('invalid job identity/length/parity')
    from run_paper_dynamic_study import REWARD_RTOL
    for i,row in enumerate(d['rows']):
        if row[0]!=d['initial_epoch']+(i+1)*300 or any(not math.isfinite(x) for x in row[:5]) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=REWARD_RTOL,abs_tol=1e-12):raise ValueError('invalid scalar clock/reward')
    for m,j in (('loss',1),('comfort',2),('energy',3),('carbon',4)):
        value=sum(-r[1] if m=='loss' else r[j] for r in d['rows'])/t['steps']
        if not math.isclose(value,d['means'][m],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('mean differs')
    if d['standalone_source_sha256']!=hashlib.sha256(standalone(t['arm'],protocol()).encode()).hexdigest():raise ValueError('standalone artifact changed')
    return d

def run_job(t):
    import numpy as np
    from smart_buildings import evaluate as ev
    from hvaclab.pipeline_entry import register
    from hvaclab.registry import resolve_policy
    from hvaclab.offhours_hold_worker import MorningAccumulator
    from kaggle_airflow_policy import KaggleAirflowPolicy
    from run_paper_dynamic_study import score_row
    p=protocol();out=result_path(t)
    if out.exists():validate(t,read(out));return
    if t['arm'] not in SETTINGS or t['steps'] not in (48,864,4032,8640):raise ValueError('unknown task')
    allowed={(r['building'],r['weather']) for r in p['baseline_rows']}
    if (t['building'],t['weather']) not in allowed:raise ValueError('unknown scenario')
    base='smart_buildings/training_scenarios' if t['building'].startswith('building_train_') else 'smart_buildings/holdout_scenarios/dev'
    folder=REPO/base/t['building']/t['weather'];env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();register()
    policy=KaggleAirflowPolicy(meta,spec,**p['v10_parameters'],**p['settings'][t['arm']]);src=standalone(t['arm'],p)
    space={};exec(compile(src,t['arm'],'exec'),space)
    shadow=ev.initialize_policy(resolve_policy('damper12_mid'),meta,spec) if t['arm']=='control' else space['FinalPolicy'](meta,spec)
    obs,_=env.reset();initial=env.current_simulation_timestamp.value/1e9;rows=[];begin=time.monotonic()
    morning=MorningAccumulator(meta['time_zone'],simulation_clock_naive=env.current_simulation_timestamp.tz is None)
    for i in range(t['steps']):
        action=ev.validate_action(policy.get_action(obs),spec);expected=ev.validate_action(shadow.get_action(obs),spec)
        if any(not np.array_equal(action[k],expected[k]) for k in action):raise ValueError('standalone or V10 zero-trend parity failed')
        obs,reward,end,trunc,_=env.step(action);row,response=score_row(env,reward);rows.append(row);morning.add(row[0],response)
        if (end or trunc) and i+1<t['steps']:raise ValueError('short rollout')
        if (i+1)%288==0:print('HEARTBEAT',i+1,'/',t['steps'],flush=True)
    means={m:sum(-r[1] if m=='loss' else r[j] for r in rows)/len(rows) for m,j in (('loss',1),('comfort',2),('energy',3),('carbon',4))}
    result=dict(status='complete_verified',task=t,protocol_sha256=sha(ROOT/'protocol.json'),initial_epoch=initial,rows=rows,means=means,morning=morning.days,changed_action_steps=policy.changed_action_steps,allocation_diagnostics=policy.hold_report(),parity_steps=t['steps'],standalone_source_sha256=hashlib.sha256(src.encode()).hexdigest(),seconds=time.monotonic()-begin)
    validate(t,result);write(out,result);print('KAGGLE_AIRFLOW_JOB_COMPLETE',task_key(t),flush=True)

def queue(tasks,label):
    import psutil
    from run_paper_lastmile import acquire_lock
    lock=acquire_lock(ROOT/'queue.lock');ROOT.joinpath('jobs').mkdir(exist_ok=True)
    pending=[];active=[];done=0
    try:
        if (ROOT/'status.json').exists():
            for item in read(ROOT/'status.json').get('active',[]):
                try:
                    proc=psutil.Process(item['pid'])
                    if proc.create_time()==item['created'] and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):raise RuntimeError('previous worker still alive')
                except psutil.NoSuchProcess:pass
        for t in tasks:
            if result_path(t).exists():validate(t,read(result_path(t)));done+=1
            else:pending.append(t)
        while pending or active:
            for item in list(active):
                code=item['proc'].poll()
                if code is None:continue
                item['log'].close();active.remove(item)
                if code:raise RuntimeError('worker failed: '+task_key(item['task']))
                validate(item['task'],read(result_path(item['task'])));done+=1
            while pending and len(active)<MAX_WORKERS and psutil.virtual_memory().available>=MIN_FREE_GIB*2**30:
                t=pending.pop(0);log=(ROOT/'jobs'/(task_key(t)+'.log')).open('a',encoding='utf-8')
                proc=subprocess.Popen([sys.executable,'-u',__file__,'job','--task',json.dumps(t)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(task=t,proc=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            write(ROOT/'status.json',dict(status='running' if active else 'waiting_for_memory',stage=label,completed=done,total=len(tasks),active=[dict(task=i['task'],pid=i['proc'].pid,created=i['created']) for i in active],available_gib=psutil.virtual_memory().available/2**30,updated_at=time.time()))
            time.sleep(3)
    except BaseException as error:
        for i in active:
            if i['proc'].poll() is None:i['proc'].terminate()
            i['proc'].wait();i['log'].close()
        write(ROOT/'status.json',dict(status='failed',stage=label,error=repr(error),active=[],updated_at=time.time()))
        raise
    finally:lock.close()
    write(ROOT/'status.json',dict(status='stage_complete',stage=label,completed=done,total=len(tasks),active=[],updated_at=time.time()))


def gate(records,reference,min_improvement):
    if not records or len(records)!=len(reference):raise ValueError('gate requires nonempty matched cases')
    if any(not math.isfinite(c['means'][k]) or not math.isfinite(b[k]) for c,b in zip(records,reference) for k in ('loss','comfort')):raise ValueError('nonfinite gate input')
    n=len(records);loss=sum(r['means']['loss'] for r in records)/n;comfort=sum(r['means']['comfort'] for r in records)/n
    base_loss=sum(r['loss'] for r in reference)/n;base_comfort=sum(r['comfort'] for r in reference)/n
    return dict(loss=loss,comfort=comfort,baseline_loss=base_loss,baseline_comfort=base_comfort,improvement=1-loss/base_loss,passed=loss<=base_loss*(1-min_improvement) and comfort<=base_comfort+1e-6 and all(c['means']['loss']<=b['loss']*1.05+1e-12 for c,b in zip(records,reference)))

def task(stage,b,w,arm,steps):return dict(stage=stage,building=b,weather=w,arm=arm,steps=steps)
def load(t):return validate(t,read(result_path(t)))

def pipeline():
    p=prepare()
    if (ROOT/'final_review.json').exists():
        old=read(ROOT/'final_review.json');folder=REPO/'experiments/submission'/('kaggle_'+old['arm'])
        if sha(folder/'submission.ipynb')!=old['notebook_sha256'] or sha(folder/'submission_policy.py')!=old['source_sha256']:raise ValueError('existing exported artifact changed')
        print('EXISTING_KAGGLE_NOTEBOOK_VERIFIED',str(folder),flush=True);return
    smoke=[task('integration','building_9002','singapore_2',a,48 if a=='control' else 864) for a in SETTINGS]
    queue(smoke,'integration')
    for t in smoke[1:]:
        if load(t)['changed_action_steps']<=0:raise ValueError('inactive allocation integration '+t['arm'])
    screen=[task('screen',b,w,a,4032) for b,w in PAIRS for a in SETTINGS];queue(screen,'screen')
    refs=[load(task('screen',b,w,'control',4032))['means'] for b,w in PAIRS]
    ranking={a:gate([load(task('screen',b,w,a,4032)) for b,w in PAIRS],refs,.02) for a in SETTINGS if a!='control'}
    write(ROOT/'screen_review.json',dict(status='complete_verified',ranking=ranking,protocol_sha256=sha(ROOT/'protocol.json')))
    eligible=[a for a in ranking if ranking[a]['passed']]
    if not eligible:
        write(ROOT/'status.json',dict(status='complete_no_candidate',stage='screen',ranking=ranking,notebook_exported=False,worker=None,updated_at=time.time()));return
    winner=min(eligible,key=lambda a:(ranking[a]['loss'],a));write(ROOT/'selection.json',dict(arm=winner,screen_review_sha256=sha(ROOT/'screen_review.json')))
    controls=[task('full',b,w,'control',8640) for b,w in (PAIRS[0],PAIRS[3])];queue(controls,'baseline_reproduction')
    cache={(r['building'],r['weather']):r for r in p['baseline_rows']}
    for t in controls:
        measured=load(t)['means'];old=cache[t['building'],t['weather']]
        if not math.isclose(measured['loss'],abs(old['mean_reward']),rel_tol=1e-9,abs_tol=1e-10):raise ValueError('fresh V10 does not reproduce cached baseline')
    full=[task('full',r['building'],r['weather'],winner,8640) for r in p['baseline_rows']];queue(full,'candidate_training_dev')
    summaries={}
    for split in ('training','dev'):
        selected=[t for t in full if t['building'].startswith('building_train_')==(split=='training')]
        references=[dict(loss=abs(cache[t['building'],t['weather']]['mean_reward']),comfort=-.6*cache[t['building'],t['weather']]['prod_regret']/8640) for t in selected]
        summaries[split]=gate([load(t) for t in selected],references,.01)
    write(ROOT/'full_review.json',dict(arm=winner,splits=summaries,protocol_sha256=sha(ROOT/'protocol.json')))
    if not all(d['passed'] for d in summaries.values()):
        write(ROOT/'status.json',dict(status='complete_no_candidate',stage='full_training_dev',notebook_exported=False,worker=None,updated_at=time.time()));return
    all_controls=[task('full',r['building'],r['weather'],'control',8640) for r in p['baseline_rows']];queue(all_controls,'paired_morning_confirmation')
    from run_paper_robustness import morning_compare
    morning={t['building']+'/'+t['weather']:morning_compare(load(dict(t,arm='control'))['morning'],load(t)['morning']) for t in full}
    for t in all_controls:
        if not math.isclose(load(t)['means']['loss'],abs(cache[t['building'],t['weather']]['mean_reward']),rel_tol=1e-9,abs_tol=1e-10):raise ValueError('full baseline cache changed')
    source=standalone(winner,p)
    from hvaclab.submission.experimental import notebook_template
    from hvaclab.submission.build import build_notebook
    output=REPO/'experiments/submission'/('kaggle_'+winner)
    if output.exists():raise FileExistsError('preserve existing notebook directory')
    output.mkdir(parents=True);(output/'submission_policy.py').write_text(source,encoding='utf-8')
    notebook=build_notebook(source,'','','',template=notebook_template(source,'kaggle_'+winner))
    write(output/'submission.ipynb',notebook)
    report=dict(status='locally_qualified_not_organizer_scored',arm=winner,splits=summaries,morning=morning,source_sha256=sha(output/'submission_policy.py'),notebook_sha256=sha(output/'submission.ipynb'),protocol_sha256=sha(ROOT/'protocol.json'),full_parity_steps=50*8640,notebook_exported=True,warning='Nonzero morning failures retained; not a comfort certificate or guaranteed Kaggle improvement.')
    write(output/'manifest.json',report);write(ROOT/'final_review.json',report)
    write(ROOT/'status.json',dict(status='complete_notebook_ready',output=str(output),worker=None,updated_at=time.time()))

def main():
    os.chdir(REPO);sys.path[:0]=[str(REPO),str(REPO/'reports/scripts')]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','job','run','watch']);parser.add_argument('--task');a=parser.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='job':run_job(json.loads(a.task))
    elif a.mode=='run':
        from run_paper_lastmile import acquire_lock
        lock=acquire_lock(ROOT/'coordinator.lock')
        try:pipeline()
        finally:lock.close()
    else:
        from run_paper_lastmile import acquire_lock
        lock=acquire_lock(ROOT/'supervisor.lock')
        try:
            for attempt in range(4):
                with (ROOT/'scheduler.log').open('a',encoding='utf-8') as log:
                    proc=subprocess.Popen([sys.executable,'-u',__file__,'run'],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                    write(ROOT/'supervisor.json',dict(status='running',pid=proc.pid,attempt=attempt,updated_at=time.time()))
                    code=proc.wait()
                if code==0:
                    from collect_kaggle_airflow_results import collect
                    cloud=Path('/home/coder/iDragonCloud')
                    output=(cloud if cloud.is_dir() else ROOT)/'hvac-kaggle-airflow-results.zip'
                    collect(REPO,output)
                    write(ROOT/'supervisor.json',dict(status='finished',bundle=str(output),updated_at=time.time()));return
                write(ROOT/'supervisor.json',dict(status='retry_wait' if attempt<3 else 'failed',attempt=attempt,exit_code=code,updated_at=time.time()))
                if attempt<3:time.sleep(30)
        finally:lock.close()
if __name__=='__main__':main()

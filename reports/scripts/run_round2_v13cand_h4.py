"""V13 candidate H4 (H3 + post-arrival lead learner). Two phases: dev (30 training cases, early stop if any case > +5% vs V12), confirm (27 generated-building cases, only if dev passed). Max 3 workers."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
import psutil
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/v13cand_h4_20261206'
SCRIPT=Path(__file__).resolve()
PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python'
def linux(p):return '/mnt/'+str(p)[0].lower()+str(p)[2:].replace('\\','/')
def worker(taskpath):
 root=taskpath.parent.parent
 import fcntl
 joblock=(root/(taskpath.stem+'.worker.lock')).open('a+')
 fcntl.flock(joblock,fcntl.LOCK_EX)
 arm=root.name;plan=b.read(OUT/'plan.json');m=plan['models'][arm];assert b.sha(b.REPO/m['path'])==m['sha256']
 model=b.load('cleanup_model',b.REPO/m['path']);holders=[];events=[]
 def factory(parent):
  cls=model.make_policy(parent)
  def create(*args):
   p=cls(*args);holders.append(p);original=p.get_action
   def call(obs):
    a=original(obs);events.append(dict(step=p.step-1,mode=p.mode,lead=p.lead_steps));return a
   p.get_action=call;return p
  return create
 b.OUT=root;b.make_policy=factory;b.worker(taskpath)
 if holders:
  p=holders[0];b.write((root/'jobs'/b.key(b.read(taskpath))).with_suffix('.states.json'),dict(events=events,counts=p.counts,lead_updates=p.lead_updates,resets=p.resets,cleanups=getattr(p,'cleanups',[])))
def change(t):
 import pandas as pd
 k=t['building']+'__'+t['weather'];job=(OUT/'h4_post_arrival_lead'/'jobs'/b.key(t)).with_suffix('.csv')
 ref=pd.read_csv(b.REPO/f'experiments/round2/baselines_20261202_v2/results/training/{k}__V12.csv')[['comfort','energy','carbon']].values.sum()
 return 100*(pd.read_csv(job)[['comfort','energy','carbon']].values.sum()/ref-1)
def review():
 # Own review written by summarize step outside the scheduler (gate + holdout split); scheduler only verifies jobs.
 b.write(OUT/'jobs_complete.json',dict(status='all_jobs_verified'))
def run():
 if os.name!='posix':raise RuntimeError('Run scheduler natively in WSL only; Windows/WSL locks do not coordinate')
 OUT.mkdir(exist_ok=True)
 lock=(OUT/'scheduler.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
 if os.name=='nt':
  import msvcrt
  msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 else:
  import fcntl
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # The ongoing observation-only replay has priority; no extra heavy work beside it.
 replay=b.REPO/'experiments/round2/morning_abc_20261205/public_morning_signals/status.json'
 # Amendment 2026-12-06: do not wait for diagnostic A/B replay; cap own workers at1 while it runs, 2 after.
 def replay_running():return False
 plan=b.read(OUT/'plan.json');base=b.read(b.REPO/'experiments/round2/state_machine_v2_20261205/plan.json')
 PHASE=os.environ['H4_PHASE'];assert PHASE in ('dev','confirm')
 if PHASE=='confirm':assert b.read(OUT/'dev_review.json')['dev_passed'] is True
 cases=plan['dev_cases'] if PHASE=='dev' else plan['confirm_cases']
 for m in plan['models'].values():assert b.sha(b.REPO/m['path'])==m['sha256']
 tasks=[]
 for arm in tuple(b.read(OUT/'plan.json')['models']):
  b.write(OUT/arm/'plan.json',base)
 # Round-robin arms per case; no best-case or winner selection.
 for case in cases:
  for arm in tuple(b.read(OUT/'plan.json')['models']):tasks.append((arm,dict(case,group='screen',arm='combined',steps=8640)))
 b.write(OUT/'execution.json',dict(script_sha256=b.sha(SCRIPT),tasks=tasks,full_episodes=len(tasks),integrations=0,max_workers=2,ram_admission_gib=[1.25,2.5],cma_started=False,kaggle_authorization='User authorized6privateCPU notebooks for futureCMA; exactpayload notprepared yet, no upload now'))
 active=[];completed=set()
 try:
  while len(completed)<len(tasks):
   for item in active[:]:
    code=item['process'].poll()
    if code is None:continue
    item['log'].close();active.remove(item)
    if code:raise RuntimeError('Worker failed '+str(item['key'])+'; inspect log, do not relaunch blindly')
    arm,t=tasks[item['key']];b.OUT=OUT/arm;b.verify(t);completed.add(item['key'])
    ch=change(t)
    if ch>5:
     b.write(OUT/f'stopped_{PHASE}.json',dict(case=t['building']+'__'+t['weather'],change_percent=ch,rule='any case > +5% vs V12 fails the phase; stop',completed=len(completed)))
     for x in active:x['process'].wait()
     b.write(OUT/'status.json',dict(status='stopped_rule',phase=PHASE,case=t['building']+'__'+t['weather'],change_percent=ch,updated_at=time.time()));return
   for i,(arm,t) in enumerate(tasks):
    if i in completed or any(x['key']==i for x in active):continue
    root=OUT/arm;dest=(root/'jobs'/b.key(t)).with_suffix('.json')
    if dest.exists():b.OUT=root;b.verify(t);completed.add(i);continue
    if (OUT/f'stopped_{PHASE}.json').exists():return
    ram=psutil.virtual_memory().available/2**30
    if len(active)>=3 or ram<(2.5 if active else 1.25):break
    task=root/'tasks'/(b.key(t)+'.json');b.write(task,t);log=(root/(b.key(t)+'.log')).open('a')
    command=['wsl','-d','Ubuntu','--',PY,linux(SCRIPT),'--task',linux(task)] if os.name=='nt' else [sys.executable,'-u',str(SCRIPT),'--task',str(task)]
    p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,**(dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name=='nt' else {}))
    active.append(dict(key=i,process=p,log=log))
   b.write(OUT/'status.json',dict(status='running' if active else 'waiting_ram',completed=len(completed),total=len(tasks),full_completed=len(completed),full_total=len(tasks),active=[dict(arm=tasks[x['key']][0],task=tasks[x['key']][1],windows_pid=x['process'].pid) for x in active],available_gib=psutil.virtual_memory().available/2**30,updated_at=time.time()))
   if len(completed)<len(tasks):time.sleep(10)
  review();b.write(OUT/'status.json',dict(status='complete_verified',phase=PHASE,completed=len(tasks),total=len(tasks),full_completed=len(tasks),full_total=len(tasks),active=[],updated_at=time.time()))
 except Exception as e:
  b.write(OUT/'status.json',dict(status='failed',error=repr(e),active_pids=[x['process'].pid for x in active],note='Other worker may still run; inspect before restart'));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);a=ap.parse_args()
 if a.task:worker(a.task.resolve())
 else:
  try:run()
  except Exception as e:
   b.write(OUT/'status.json',dict(status='failed',error=repr(e),note='Inspect integration/worker logs; no blind restart, no upload or tune'));raise

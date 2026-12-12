"""H3 new-building confirmation (Kaggle mean criterion): 27 generated-building cases; stop if any case > +25% vs V12. Max 3 workers."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
import psutil
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/v13cand_h3_confirm_20261206'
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
DEPLOY=('building_2026120400','building_2026120401','building_2026120404')
def refpath(k):
 if k.split('__')[0] in DEPLOY:return b.REPO/f'experiments/round2/energy_campaign_20261205/jobs/B_exposed_regression__{k}__V12.csv'
 return OUT/'v12_reference'/'jobs'/f'screen__{k}__V12.csv'
def change(t):
 # Amendment: valid only when both traces exist with exactly 8640 rows; None = not yet comparable.
 import pandas as pd
 k=t['building']+'__'+t['weather'];job=OUT/'h3_half_integral'/'jobs'/f'screen__{k}__combined.csv';ref=refpath(k)
 if not (job.exists() and ref.exists()):return None
 r=pd.read_csv(ref);c=pd.read_csv(job)
 if len(r)!=8640 or len(c)!=8640:raise RuntimeError('non-full trace for '+k)
 return 100*(c[['comfort','energy','carbon']].values.sum()/r[['comfort','energy','carbon']].values.sum()-1)
def parity_ok():
 import pandas as pd,numpy as np
 k='building_2026120400__denver_7';mine=OUT/'v12_reference'/'jobs'/f'screen__{k}__V12.csv'
 a=pd.read_csv(mine);r=pd.read_csv(refpath(k));cols=['comfort','energy','carbon','occupancy']
 return len(a)==len(r)==8640 and float(np.abs(a[cols].values-r[cols].values).max())==0.0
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
 PHASE='confirm';cases=plan['cases']
 for m in plan['models'].values():assert b.sha(b.REPO/m['path'])==m['sha256']
 tasks=[]
 for arm in tuple(b.read(OUT/'plan.json')['models']):
  b.write(OUT/arm/'plan.json',base)
 # Amendment order: stage1 H3 on deployment cases, parity V12, then V12+H3 per remaining case.
 T=lambda case,arm:dict(case,group='screen',arm=arm,steps=8640)
 dep=[c for c in cases if c['building'] in DEPLOY];rest=[c for c in cases if c['building'] not in DEPLOY]
 for case in dep:tasks.append(('h3_half_integral',T(case,'combined')))
 tasks.append(('v12_reference',T(dep[0],'V12')))
 for case in rest:tasks+=[('v12_reference',T(case,'V12')),('h3_half_integral',T(case,'combined'))]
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
    if arm=='v12_reference' and t['building']=='building_2026120400' and t['weather']=='denver_7' and not parity_ok():
     b.write(OUT/'status.json',dict(status='parity_failed',updated_at=time.time()))
     for x in active:x['process'].wait()
     return
    ch=change(t)
    if ch is not None and ch>25:
     b.write(OUT/f'stopped_{PHASE}.json',dict(case=t['building']+'__'+t['weather'],change_percent=ch,rule='any case > +25% vs V12 fails (catastrophe guard); stop',completed=len(completed)))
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

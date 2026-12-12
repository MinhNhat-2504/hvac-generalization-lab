"""Local A/B/C: frozen models, real integrations before30 full episodes, max2workers."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
import psutil
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/cooling_recovery_backup_20261205'
SCRIPT=Path(__file__).resolve()
PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python'
def linux(p):return '/mnt/'+str(p)[0].lower()+str(p)[2:].replace('\\','/')
def worker(taskpath):
 root=taskpath.parent.parent
 import fcntl
 joblock=(root/(taskpath.stem+'.worker.lock')).open('a+')
 fcntl.flock(joblock,fcntl.LOCK_EX)
 arm=root.name;plan=b.read(OUT/'plan.json');m=plan['models'][arm];assert b.sha(b.REPO/m['path'])==m['sha256']
 model=b.load('abc_model',b.REPO/m['path']);holders=[];events=[]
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
  p=holders[0];b.write((root/'jobs'/b.key(b.read(taskpath))).with_suffix('.states.json'),dict(events=events,counts=p.counts,lead_updates=p.lead_updates,resets=p.resets,recovery_diagnostics=p.recovery_diagnostics))
def review():
 import review_energy_campaign as r
 plan=b.read(OUT/'plan.json');reports={}
 for arm in ('joint','lead_only','target_only'):
  b.OUT=OUT/arm;r.OUT=OUT/arm;pairs=[]
  for case in plan['cases']:
   t=dict(case,group='screen',arm='combined',steps=8640);v=b.verify(t);pairs.append((r.cached_reference(case,v),v))
  report=r.summarize(pairs);report['legacy_gates_diagnostic_only']=report.pop('gates');report['gates']=dict(mean_loss_1pct=report['loss_change_percent']<=-1,each_case_5pct=all(c['candidate']['loss']<=c['reference']['loss']*1.05+1e-6 for c in report['cases']));report['passed']=all(report['gates'].values());reports[arm]=report
 # Secondary comparison to C, separately from primary V12 gates.
 secondary={}
 for arm in ('joint','lead_only','target_only'):
  b.OUT=OUT/arm;r.OUT=OUT/arm;pairs=[]
  for case in plan['cases']:
   t=dict(case,group='screen',arm='combined',steps=8640);v=b.verify(t);oldroot=b.REPO/'experiments/round2/morning_abc_20261205/C';b.OUT=oldroot;old=b.verify(t);old['cached_path']=str((oldroot/'jobs'/b.key(t)).with_suffix('.csv'));b.OUT=OUT/arm;pairs.append((old,v))
  secondary[arm]=r.summarize(pairs)
 b.write(OUT/'versus_C_review.json',dict(arms=secondary,scope='Secondary descriptive comparison; V12loss1%/case5% gates govern primary'))
 b.write(OUT/'review.json',dict(status='complete_verified',primary='joint',primary_passed=reports['joint']['passed'],arms=reports,uploads=0,leaderboard_submitted=False,selection='lead/target diagnostic only, joint primary; no auto expansion/tuning/upload'))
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
 def replay_running():
  st=b.read(replay)['status']
  if st=='failed':raise RuntimeError('Read-only replay failed; inspect before starting cooling trial')
  return st!='complete_verified'
 frozen=b.read(OUT/'frozen_execution_protocol.json')
 for name,digest in frozen['sources'].items():assert b.sha(b.REPO/name)==digest,name
 trigger=b.read(b.REPO/'experiments/round2/morning_abc_20261205/trigger_screen/result.json');assert trigger['status']=='complete_development_screen' and trigger['gate_qualified']==0
 plan=b.read(OUT/'plan.json');base=b.read(b.REPO/'experiments/round2/state_machine_v2_20261205/plan.json')
 for m in plan['models'].values():assert b.sha(b.REPO/m['path'])==m['sha256']
 tasks=[]
 for arm in ('joint','lead_only','target_only'):
  b.write(OUT/arm/'plan.json',base)
  receipt=OUT/'integration'/(arm+'.json')
  if not receipt.exists():
   with (OUT/(arm+'.integration.log')).open('a') as f:subprocess.run([sys.executable,'-u',str(b.REPO/'reports/scripts/integrate_round2_cooling_recovery.py'),'--arm',arm],stdout=f,stderr=subprocess.STDOUT,check=True)
  result=b.read(receipt);assert result['status']=='pass' and result['model_sha256']==plan['models'][arm]['sha256']
 # Round-robin arms per case; no best-case or winner selection.
 for case in plan['cases']:
  for arm in ('joint','lead_only','target_only'):tasks.append((arm,dict(case,group='screen',arm='combined',steps=8640)))
 b.write(OUT/'execution.json',dict(script_sha256=b.sha(SCRIPT),tasks=tasks,full_episodes=30,integrations=3,max_workers=2,ram_admission_gib=[1.25,2.5],cma_started=False,kaggle_authorization='User authorized6privateCPU notebooks for futureCMA; exactpayload notprepared yet, no upload now'))
 active=[];completed=set()
 try:
  while len(completed)<len(tasks):
   for item in active[:]:
    code=item['process'].poll()
    if code is None:continue
    item['log'].close();active.remove(item)
    if code:raise RuntimeError('Worker failed '+str(item['key'])+'; inspect log, do not relaunch blindly')
    arm,t=tasks[item['key']];b.OUT=OUT/arm;b.verify(t);completed.add(item['key'])
   for i,(arm,t) in enumerate(tasks):
    if i in completed or any(x['key']==i for x in active):continue
    root=OUT/arm;dest=(root/'jobs'/b.key(t)).with_suffix('.json')
    if dest.exists():b.OUT=root;b.verify(t);completed.add(i);continue
    ram=psutil.virtual_memory().available/2**30
    if len(active)>=(1 if replay_running() else 2) or ram<(2.5 if active else 1.25):break
    task=root/'tasks'/(b.key(t)+'.json');b.write(task,t);log=(root/(b.key(t)+'.log')).open('a')
    command=['wsl','-d','Ubuntu','--',PY,linux(SCRIPT),'--task',linux(task)] if os.name=='nt' else [sys.executable,'-u',str(SCRIPT),'--task',str(task)]
    p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,**(dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name=='nt' else {}))
    active.append(dict(key=i,process=p,log=log))
   b.write(OUT/'status.json',dict(status='running' if active else 'waiting_ram',completed=len(completed),total=len(tasks),full_completed=len(completed),full_total=30,active=[dict(arm=tasks[x['key']][0],task=tasks[x['key']][1],windows_pid=x['process'].pid) for x in active],available_gib=psutil.virtual_memory().available/2**30,updated_at=time.time()))
   if len(completed)<len(tasks):time.sleep(10)
  review();b.write(OUT/'status.json',dict(status='complete_verified',completed=30,total=30,full_completed=30,full_total=30,active=[],updated_at=time.time()))
 except Exception as e:
  b.write(OUT/'status.json',dict(status='failed',error=repr(e),active_pids=[x['process'].pid for x in active],note='Other worker may still run; inspect before restart'));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);a=ap.parse_args()
 if a.task:worker(a.task.resolve())
 else:
  try:run()
  except Exception as e:
   b.write(OUT/'status.json',dict(status='failed',error=repr(e),note='Inspect integration/worker logs; no blind restart, no upload or tune'));raise

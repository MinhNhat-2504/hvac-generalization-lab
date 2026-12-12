import os,signal,sys,time
from pathlib import Path
import psutil
repo=Path(__file__).resolve().parents[2];sys.path.insert(0,str(repo/'reports/scripts'))
import energy_campaign_worker as b
for p in psutil.process_iter(['pid','cmdline']):
 cmd=p.info['cmdline'] or []
 if p.pid!=os.getpid() and any(str(x).endswith('run_round2_morning_abc.py') for x in cmd):
  p.terminate();print('Stopped ABC',p.pid)
time.sleep(2)
root=repo/'experiments/round2/morning_abc_20261205';history=root/'collision_recovery';history.mkdir(exist_ok=True)
for arm in ('A','B','C'):
 b.OUT=root/arm
 for taskfile in (root/arm/'tasks').glob('*.json'):
  t=b.read(taskfile);result=root/arm/'jobs'/(b.key(t)+'.json')
  if result.exists():
   try:b.verify(t);print('VERIFIED',arm,b.key(t));continue
   except Exception as e:print('QUARANTINE',arm,b.key(t),str(e))
  for f in (root/arm/'jobs').glob(b.key(t)+'.*'):
   dst=history/arm/f.name;dst.parent.mkdir(exist_ok=True)
   if not dst.exists():f.rename(dst)
print('RECOVERY_AUDIT_DONE')

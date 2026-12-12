"""Read-only public-channel replay; frozen ABC actions and original traces untouched."""
import argparse,csv,sys,subprocess,time,os,json
from pathlib import Path
import numpy as np
import energy_campaign_worker as b
ABC=b.REPO/'experiments/round2/morning_abc_20261205';OUT=ABC/'public_morning_signals'
def worker(arm,case):
 import fcntl
 root=OUT/arm;root.mkdir(parents=True,exist_ok=True);lock=(root/(case['building']+'__'+case['weather']+'.lock')).open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 completed=root/'jobs'/b.key(dict(case,group='screen',arm='combined',steps=8640))
 if completed.with_suffix('.signals.json').exists():return
 plan=b.read(ABC/'plan.json');m=plan['models'][arm];assert b.sha(b.REPO/m['path'])==m['sha256'];model=b.load('signal_model',b.REPO/m['path']);root=OUT/arm;b.OUT=root
 task=dict(case,group='screen',arm='combined',steps=8640);taskfile=root/'tasks'/(b.key(task)+'.json');b.write(taskfile,task);b.write(root/'plan.json',b.read(ABC/arm/'plan.json'))
 original=ABC/arm/'jobs'/b.key(task);reference=b.read(original.with_suffix('.json'));assert b.sha(original.with_suffix('.csv'))==reference['trace_sha256']
 signals=[]
 def factory(parent):
  cls=model.make_policy(parent)
  def create(*args):
   p=cls(*args);get=p.get_action
   def call(obs):
    core=p.core;lo,hi=core._comfort_band;ts=np.array([core._denormalize_zone_temp(obs[i]) for c in core.ahu_controllers for _,i,_ in c['zones']]);cold=np.maximum(lo-ts,0);hot=np.maximum(ts-hi,0)
    people=float(obs[p.occupancy_idx]);comfort=float(obs[p.comfort_now_idx]);a=get(obs)
    row=dict(step=len(signals),public_people=people,comfort_mode=comfort,mode=p.mode,lead_steps=p.lead_steps,zone_count=len(ts),fraction_below=float(np.mean(ts<lo)),fraction_above=float(np.mean(ts>hi)),fraction_outside=float(np.mean((ts<lo)|(ts>hi))),mean_cold_gap=float(cold.mean()),mean_hot_gap=float(hot.mean()),worst_gap=float(max(cold.max(),hot.max())),recovery_at_cap=int(p.mode=='RECOVERY' and p.lead_steps>=60),demand_direction='mixed' if cold.max()>0 and hot.max()>0 else ('heating' if cold.max()>0 else ('cooling' if hot.max()>0 else 'inside_band')))
    row['dominant_demand']='heating' if cold.mean()>hot.mean() else ('cooling' if hot.mean()>cold.mean() else 'balanced');signals.append(row);return a
   p.get_action=call;return p
  return create
 b.make_policy=factory;b.worker(taskfile)
 current=root/'jobs'/b.key(task)
 with original.with_suffix('.csv').open() as f:old=list(csv.DictReader(f))
 with current.with_suffix('.csv').open() as f:new=list(csv.DictReader(f))
 assert len(old)==len(new)==len(signals)==8640
 for x,y in zip(old,new):
  assert x.keys()==y.keys()
  for k in x:assert np.isclose(float(x[k]),float(y[k]),rtol=1e-6,atol=1e-9),(arm,case,k)
 path=current.with_suffix('.public.csv')
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(signals[0]));w.writeheader();w.writerows(signals)
 arrivals=[i for i,x in enumerate(signals) if i>0 and x['public_people']>0 and signals[i-1]['public_people']<=0];mornings=[]
 for start in arrivals:
  windows={}
  for name,left,right in [('first_2h',0,24),('hours_2_to_6',24,72),('first_6h',0,72)]:
   segment=signals[start+left:min(start+right,len(signals))];active=[x for x in segment if x['public_people']>0]
   windows[name]=dict(observed_steps=len(segment),public_occupied_steps=len(active),mean_zone_fraction_outside=float(np.mean([x['fraction_outside'] for x in active])) if active else None,mean_fraction_cold=float(np.mean([x['fraction_below'] for x in active])) if active else None,mean_fraction_hot=float(np.mean([x['fraction_above'] for x in active])) if active else None)
  previous=[];j=start-1
  while j>=0 and signals[j]['mode']=='RECOVERY':previous.append(signals[j]);j-=1
  directions={d:sum(x['dominant_demand']==d for x in previous) for d in ('heating','cooling','balanced')}
  mornings.append(dict(arrival_step=start,windows=windows,arrival_worst_gap=signals[start]['worst_gap'],late_observed=signals[start]['worst_gap']>.2,recovery_steps=len(previous),cap_steps=sum(x['recovery_at_cap'] for x in previous),recovery_demand_counts=directions))
 b.write(current.with_suffix('.signals.json'),dict(status='complete_parity_verified',arm=arm,case=case,public_trace_sha256=b.sha(path),original_trace_sha256=reference['trace_sha256'],original_scalar_columns_checked=True,frames=8640,mornings=mornings,scope='Pre-action PUBLIC received temperatures and band; sensor age retained, not post-step true T. All zones equally weighted, NOT occupied-zone weighted. Arrival uses public building headcount; first episode occupied frame excluded. Thermal demand direction is not measured coil heating/cooling power. Morning windows truncated explicitly at episode end.'))
 print('PUBLIC_SIGNALS_VERIFIED',arm,case['weather'],flush=True)
def run():
 OUT.mkdir(exist_ok=True)
 import psutil
 # Adopt unfinished old read-only worker before resuming reprioritized queue.
 for proc in psutil.process_iter(['pid','cmdline']):
  cmd=proc.info['cmdline'] or []
  if '--arm' in cmd and any(str(x).endswith('measure_round2_public_morning_signals.py') for x in cmd):
   while proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE:time.sleep(5)
 import fcntl
 lock=(OUT/'scheduler.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cases=b.read(ABC/'plan.json')['cases'];ordered=sorted(cases,key=lambda c:c['weather']!='phoenix_4');tasks=[(a,c) for a in ('C','A','B') for c in ordered]
 for i,(a,c) in enumerate(tasks):
  stem=OUT/a/'jobs'/b.key(dict(c,group='screen',arm='combined'))
  if stem.with_suffix('.signals.json').exists():
   if a=='C':subprocess.run([sys.executable,str(b.REPO/'reports/scripts/screen_round2_public_triggers.py')],check=True)
   continue
  b.write(OUT/'status.json',dict(status='running',completed=i,total=30,arm=a,case=c,workers=1,scope='Read-only full replay to capture missing public channels, no controller change'))
  log=OUT/(a+'__'+c['building']+'__'+c['weather']+'.log')
  with log.open('a') as f:subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--arm',a,'--case',json.dumps(c)],stdout=f,stderr=subprocess.STDOUT,check=True)
 subprocess.run([sys.executable,str(b.REPO/'reports/scripts/screen_round2_public_triggers.py')],check=True)
 b.write(OUT/'status.json',dict(status='complete_verified',completed=30,total=30))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--arm');ap.add_argument('--case');args=ap.parse_args();worker(args.arm,json.loads(args.case)) if args.arm else run()

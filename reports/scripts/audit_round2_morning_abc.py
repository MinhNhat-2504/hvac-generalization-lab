"""Independent exact-path ABC audit and matched-clock accounting; no rollout."""
import csv,statistics
from pathlib import Path
import energy_campaign_worker as b
ROOT=b.REPO/'experiments/round2/morning_abc_20261205'
def readcsv(p):
 with p.open() as f:return list(csv.DictReader(f))
def totals(rows):return dict(loss=-sum(float(x['reward']) for x in rows),**{k:sum(float(x[k]) for x in rows) for k in ('comfort','energy','carbon')})
def main():
 plan=b.read(ROOT/'plan.json');seen=set();ledger=[];cases={};summaries={}
 for arm in ('A','B','C'):
  b.OUT=ROOT/arm;records=[]
  for case in plan['cases']:
   ident=(arm,case['building'],case['weather']);assert ident not in seen;seen.add(ident)
   t=dict(case,group='screen',arm='combined',steps=8640);stem=ROOT/arm/'jobs'/b.key(t);v=b.verify(t);rows=readcsv(stem.with_suffix('.csv'));ref=readcsv(b.ROOT/'results/training'/(case['building']+'__'+case['weather']+'__V12.csv'))
   assert len(rows)==len(ref)==8640
   for x,y in zip(rows,ref):assert float(x['epoch'])==float(y['epoch']) and float(x['occupancy'])==float(y['occupancy'])
   events=b.read(stem.with_suffix('.states.json'))['events'];assert len(events)==8640 and all(x['step']==i for i,x in enumerate(events))
   a=totals(ref);z=totals(rows);change=100*(z['loss']/a['loss']-1);records.append(dict(case=case,reference=a,candidate=z,change_percent=change,passes_case=z['loss']<=a['loss']*1.05+8640e-6))
   ledger.append(dict(identity=ident,result_path=stem.with_suffix('.json').relative_to(b.REPO).as_posix(),trace_sha256=v['trace_sha256']));cases[ident]=(rows,ref,events)
  ratio=100*(sum(x['candidate']['loss'] for x in records)/sum(x['reference']['loss'] for x in records)-1)
  summaries[arm]=dict(loss_change_percent=ratio,passed=ratio<=-1 and all(x['passes_case'] for x in records),cases=records)
 assert len(ledger)==30
 outliers=[]
 for item in summaries['C']['cases']:
  if item['passes_case']:continue
  case=item['case'];identity=('C',case['building'],case['weather']);rows,ref,events=cases[identity];modes={};hours={};occupancy={};contrast={}
  for i,(x,y,e) in enumerate(zip(rows,ref,events)):
   for bucket,key in [(modes,e['mode']),(hours,str(int(float(x['hour'])))),(occupancy,'occupied' if float(x['occupancy'])>0 else 'empty')]:
    d=bucket.setdefault(key,dict(steps=0,reference_loss=0.,candidate_loss=0.,comfort_delta=0.,energy_carbon_delta=0.));d['steps']+=1;d['reference_loss']-=float(y['reward']);d['candidate_loss']-=float(x['reward']);d['comfort_delta']+=float(x['comfort'])-float(y['comfort']);d['energy_carbon_delta']+=float(x['energy'])+float(x['carbon'])-float(y['energy'])-float(y['carbon'])
  for arm in ('A','B'):
   other=cases[(arm,case['building'],case['weather'])][0];diff={}
   for mode in ('OFF','WEEKEND','RECOVERY','OCCUPIED'):
    indices=[i for i,e in enumerate(events) if e['mode']==mode];diff[mode]=dict(loss_delta_C_minus_arm=sum(-float(rows[i]['reward'])+float(other[i]['reward']) for i in indices),**{component:sum(float(rows[i][component+'_weighted_energy'])+float(rows[i][component+'_weighted_carbon'])-float(other[i][component+'_weighted_energy'])-float(other[i][component+'_weighted_carbon']) for i in indices) for component in b.COMPONENTS})
   contrast[arm]=diff
  for d in list(modes.values())+list(hours.values())+list(occupancy.values()):d['loss_delta']=d['candidate_loss']-d['reference_loss']
  assert abs(sum(x['loss_delta'] for x in modes.values())-(item['candidate']['loss']-item['reference']['loss']))<1e-8
  outliers.append(dict(case=case,change_percent=item['change_percent'],modes=modes,hours=hours,occupancy=occupancy,C_minus_controls=contrast))
 archives=list((ROOT/'collision_recovery').rglob('*denver_7*'))
 b.write(ROOT/'independent_audit.json',dict(status='verified_30_unique_full_episodes',primary='C',primary_passed=summaries['C']['passed'],arms=summaries,input_ledger=ledger,excluded_collision_recovery_files=[x.relative_to(b.REPO).as_posix() for x in archives if x.is_file()],archive_inclusion_count=0,scope='Exact plan paths only, no recursive result aggregation. Same-clock mode accounting descriptive, NOT isolated causal plant mechanism.',outliers_C=outliers))
 for arm,s in summaries.items():print(arm,round(s['loss_change_percent'],4),s['passed'])
 for o in outliers:
  print('C_OUTLIER',o['case']['weather'],o['change_percent']);print('MODES',o['modes']);print('OCCUPANCY',o['occupancy']);print('C_MINUS_A',o['C_minus_controls']['A'])
if __name__=='__main__':main()

"""Development trigger screen. C remains primary; oracle suffix substitution is NOT a rollout."""
import csv,itertools
from pathlib import Path
import numpy as np
import energy_campaign_worker as b
ROOT=b.REPO/'experiments/round2/morning_abc_20261205';SIGNALS=ROOT/'public_morning_signals';OUT=ROOT/'trigger_screen'
FORBIDDEN={'atlanta_1','fairbanks_1','fairbanks_8','phoenix_5'}
THRESHOLDS=(.1,.25,.5,.75)
DEADLINE_STEPS=2304
PHOENIX_MAX_CHANGE_PERCENT=3.

def rank_rules(feasible):
 ranked=[]
 for entry in feasible:
  rule=entry['rule'];index=THRESHOLDS.index(rule['threshold']);neighbors=[]
  for other in feasible:
   q=other['rule']
   if all(q[k]==rule[k] for k in ('n','horizon','signal','require_cooling')) and abs(THRESHOLDS.index(q['threshold'])-index)==1:neighbors.append(q['threshold'])
  if not neighbors:continue
  x=dict(entry);x['passing_adjacent_thresholds']=sorted(neighbors)
  # Prefer stability, then fewer feature groups, own-state signals, shorter horizon/sample; no best-loss tie-break.
  x['selection_key']=(-len(neighbors),int(rule['require_cooling']),int(rule['signal'] in ('outside','hot')),int(rule['horizon']=='first_6h'),rule['n'],rule['signal'],rule['threshold']);ranked.append(x)
 return sorted(ranked,key=lambda x:x['selection_key'])
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 cases=b.read(ROOT/'plan.json')['cases'];data={};missing=[]
 for c in cases:
  key=b.key(dict(c,group='screen',arm='combined'));stem=SIGNALS/'C/jobs'/key;receipt=stem.with_suffix('.signals.json')
  if not receipt.exists():missing.append(c);continue
  d=b.read(receipt);assert d['status']=='complete_parity_verified' and b.sha(stem.with_suffix('.public.csv'))==d['public_trace_sha256']
  old=ROOT/'C/jobs'/key;meta=b.read(old.with_suffix('.json'));assert b.sha(old.with_suffix('.csv'))==d['original_trace_sha256']==meta['trace_sha256']
  original=rows(old.with_suffix('.csv'));baseline=rows(b.ROOT/'results/training'/(c['building']+'__'+c['weather']+'__V12.csv'));assert len(original)==len(baseline)==8640
  for i,(x,y) in enumerate(zip(original,baseline)):assert int(x['step'])==i and float(x['epoch'])==float(y['epoch'])
  data[c['weather']]=dict(case=c,mornings=d['mornings'],loss=-np.array([float(x['reward']) for x in original]),ref=-np.array([float(x['reward']) for x in baseline]))
 if missing:b.write(OUT/'status.json',dict(status='waiting_for_verified_C_signals',available=len(data),total=10,missing=missing));return
 rules=[]
 # Fixed modest family, all use firstN COMPLETE2h/6h public-arrival windows.
 for n,horizon,signal,threshold,cooling in itertools.product((3,5,8),('first_2h','first_6h'),('outside','hot','late','capped'),THRESHOLDS,(False,True)):
  rules.append(dict(n=n,horizon=horizon,signal=signal,threshold=threshold,require_cooling=cooling))
 allreports=[]
 for rule in rules:
  triggers={}
  for name,d in data.items():
   m=d['mornings'][:rule['n']];end=m[-1]['arrival_step']+(24 if rule['horizon']=='first_2h' else 72) if len(m)==rule['n'] else None
   trigger=None
   if end is not None and end<=8640:
    w=[x['windows'][rule['horizon']] for x in m]
    if all(x['public_occupied_steps']>0 and x['observed_steps']==(24 if rule['horizon']=='first_2h' else 72) for x in w):
     if rule['signal']=='outside':value=float(np.mean([x['mean_zone_fraction_outside'] for x in w]))
     elif rule['signal']=='hot':value=float(np.mean([x['mean_fraction_hot'] for x in w]))
     elif rule['signal']=='late':value=float(np.mean([x['late_observed'] for x in m]))
     else:value=float(np.mean([x['cap_steps']>0 for x in m]))
     heating=sum(x['recovery_demand_counts']['heating'] for x in m);cooling=sum(x['recovery_demand_counts']['cooling'] for x in m)
     cool_ok=cooling>0 and cooling/max(1,heating+cooling)>=.75
     if value>=rule['threshold'] and (not rule['require_cooling'] or cool_ok):trigger=end
   triggers[name]=trigger
  if triggers['phoenix_4'] is None or triggers['phoenix_4']>DEADLINE_STEPS or any(triggers[x] is not None for x in FORBIDDEN):continue
  sim=[]
  for name,d in data.items():
   t=triggers[name];loss=float(d['loss'].sum()) if t is None else float(d['loss'][:t].sum()+d['ref'][t:].sum());ref=float(d['ref'].sum());sim.append(dict(weather=name,trigger_step=t,loss=loss,reference=ref,change_percent=100*(loss/ref-1),case_pass=loss/8640<=ref/8640*1.05+1e-6))
  gain=100*(sum(x['loss'] for x in sim)/sum(x['reference'] for x in sim)-1);passed=gain<=-1 and all(x['case_pass'] for x in sim) and next(x['change_percent'] for x in sim if x['weather']=='phoenix_4')<=PHOENIX_MAX_CHANGE_PERCENT
  allreports.append(dict(rule=rule,triggers=triggers,loss_change_percent=gain,passed=passed,cases=sim))
 feasible=[x for x in allreports if x['passed']];ranked=rank_rules(feasible)
 amendment=b.read(OUT/'amendment_day8_robust_selection.json');assert b.sha(Path(__file__).resolve())==amendment['new_source_sha256'],'Selector changed after amendment'
 b.write(OUT/'result.json',dict(status='complete_development_screen',candidate_rules=len(rules),specificity_qualified=len(allreports),oracle_qualified=len(feasible),gate_qualified=len(ranked),selected_rule=ranked[0] if ranked else None,ranking=ranked,amendment_sha256=b.sha(OUT/'amendment_day8_robust_selection.json'),decision='retain_for_new_prospective_validation' if ranked else 'abandon_fallback_under_this_finite_signal_family',reports=allreports,scope='Posthoc development selection on seen10cases with user-defined target/control labels. Signals causal at window close. Idealized C-prefix/V12-suffix assumes immediate plant/controller state replacement; NOT achieved gain, independent validation, or physical safety guarantee. No live policy usesweatherID.',next='Ifnone qualifies, no tuning/fallback sweep; ifqualifies freezeone rule and new test before deployment.'))
 b.write(OUT/'status.json',dict(status='complete',oracle_qualified=len(feasible),gate_qualified=len(ranked)))
 print('TRIGGER_SCREEN_COMPLETE',len(feasible),'/',len(rules),flush=True)
if __name__=='__main__':main()

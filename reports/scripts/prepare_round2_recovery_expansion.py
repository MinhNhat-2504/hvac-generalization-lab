"""Stage expanded evaluation; fail closed until public-signal and trigger reviews finish."""
import argparse,json
from pathlib import Path
import energy_campaign_worker as b
ABC=b.REPO/'experiments/round2/morning_abc_20261205';OUT=b.REPO/'experiments/round2/recovery_expansion_20261205'
def prepare():
 if (OUT/'cohort_draft.json').exists():return
 old=b.read(ABC/'plan.json')['cases'];allcases=b.read(ABC/'C/plan.json')['training'];used={(c['building'],c['weather']) for c in old};extra=[c for c in allcases if (c['building'],c['weather']) not in used];assert len(extra)==20
 b.write(OUT/'cohort_draft.json',dict(status='draft_not_source_or_protocol_lock',development=old,additional_exposed_training=extra,fresh_geometry=dict(seed_start=2026120600,seed_end_exclusive=2026120650,accept_count=5,weather_strips=['atlanta_2','denver_7','fairbanks_1','phoenix_4','singapore_7'],case_count=25,selection='Ascending seeds, first5 geometrically valid by official generator, no reward-based rejection. Geometrychecks20m2minimumzone and28..85zones matchpreviousgenerationrules; fail ratherthan loosen limits ifnot5valid.',weather_scope='Known weather strips on NEWgeometry, NOT unseen-weather claim',generation='Only AFTER selectedsource/protocolfreeze; no geometry/results generated now'),arms=['V12','frozen_C','one_selected_candidate'],primary='Exactly one candidate selected from development before newgeometryruns; A/B and cooling lead/target variants remain diagnostic only',sentinels=[dict(building='building_train_8',weather='phoenix_4',reason='C +12.79% primaryoutlier'),dict(building='building_train_8',weather='denver_6',reason='A +7.65% regression, do not ignore')],reporting='Separate development10, exposedextra20 and newgeometry25; equalcaseweights, perbuilding/climate, arrival0..2h/2..6h, mixed/cold/hotfractions, leadcap, allmorningfailures and deviceaccounting. No pooledmean hiding cohort failures.',criteria='Each evaluated cohort separately: >=1% meanlossgain vsV12, eachcase<=5%regression; comfort diagnostic. Sentinel cases mustpass5%, even if aggregatepasses. Candidate vsC secondary; freshgeometry afterone-pass no retuning on failures.',order='Finishdiagnostics -> selectonecandidate -> freezeexactsource/protocol -> integration -> fulltraining30 plusnewgeometry25. WEEKEND-only diagnostic ablation, no promotion.',independence='The extra20trainingcases have priorV12/controllerhistory; nevercallthem independent. Freshgeometry seedrange must be audited against allprevious scenarioIDs before generation; collisions stop generation.',simulator_manifest_sha256=b.sha(b.ROOT/'manifest.json'),locked_source=False,full_runs_started=False))
def prerequisites():
 missing=[]
 for c in b.read(ABC/'plan.json')['cases']:
  p=ABC/'public_morning_signals/C/jobs'/(b.key(dict(c,group='screen',arm='combined'))+'.signals.json')
  if not p.exists():missing.append(c);continue
  d=b.read(p);assert d['status']=='complete_parity_verified' and d['frames']==8640
  assert b.sha(p.with_name(p.name.replace('.signals.json','.public.csv')))==d['public_trace_sha256']
 trigger=ABC/'trigger_screen/result.json';decision=b.read(trigger) if trigger.exists() else None
 return dict(public_signals_complete=not missing,missing_signals=missing,trigger_complete=decision is not None and decision.get('status')=='complete_development_screen',trigger_sha256=b.sha(trigger) if trigger.exists() else None,gate_qualified=decision.get('gate_qualified') if decision else None)
def freeze(model,decisionfile):
 status=prerequisites();assert status['public_signals_complete'] and status['trigger_complete'],'Publicsignals/triggerreview incomplete: no sourcefreeze or fullruns'
 p=Path(model).resolve();d=Path(decisionfile).resolve();assert p.is_relative_to(b.REPO) and d.is_relative_to(b.REPO)
 selection=b.read(d);assert selection['trigger_review_sha256']==status['trigger_sha256'];assert selection['selected_model_sha256']==b.sha(p);assert selection['primary_candidate_count']==1
 # Never overwrite a locked source or reselect a candidate after full evaluation.
 lock=OUT/'frozen_protocol.json';assert not lock.exists(),'Create a new version; protocol already frozen'
 b.write(lock,dict(status='source_and_protocol_frozen_not_started',source_path=p.relative_to(b.REPO).as_posix(),source_sha256=b.sha(p),decision_sha256=b.sha(d),prerequisites=status,cohort_draft_sha256=b.sha(OUT/'cohort_draft.json'),next='Freeze generator/worker/dependencies before materialization; no evaluation launch implemented by this command.',full_runs_started=False))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','status','freeze']);ap.add_argument('--model');ap.add_argument('--decision');a=ap.parse_args();prepare()
 if a.command=='freeze':assert a.model and a.decision;freeze(a.model,a.decision)
 else:b.write(OUT/'readiness.json',dict(status='waiting_for_evidence',prerequisites=prerequisites(),full_runs_started=False));print(json.dumps(prerequisites(),indent=2))
if __name__=='__main__':main()

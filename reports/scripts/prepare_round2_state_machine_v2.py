import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205'
def main():
    assert not (OUT/'intervention_plan.json').exists()
    original=b.read(b.REPO/'experiments/round2/state_machine_20261205/intervention_plan.json');cases=original['screen'];old=b.read(b.OUT/'plan.json');b.write(OUT/'plan.json',old)
    smoke=[cases[0],next(c for c in cases if c['weather']=='fairbanks_8')]
    tasks=[dict(c,group='integration',arm=a,steps=48) for c in smoke for a in ('V12','combined')]+[dict(c,group='screen',arm='combined',steps=8640) for c in cases]
    names=['reports/scripts/round2_state_machine_v2.py','reports/scripts/run_round2_state_machine_v2.py']
    b.write(OUT/'intervention_plan.json',dict(status='locked_before_v2_outcomes',screen=cases,tasks=tasks,code_sha256={n:b.sha(b.REPO/n) for n in names},parameters=dict(off_K=5,weekend_K=8,safety_release_K=2,safety_min_actual_steps=12,initial_lead_steps=36,lead_bounds=[12,60],late_tolerance_K=.2,late_increment_steps=6,early_decrement_steps=3),criteria='Primary meanloss>=1%better;meancomfort<=ref1.02+1e-6;eachcase andbuildingmeanloss<=ref1.02+1e-6. All morning regressions and mode energy retained. No selection by observed climate.',differences='V1 OFF/WEEKEND triggers preserved. Isolated V12 goal cores in RECOVERY and per-AHU safety; safety goal band expanded2K, occupied core unchanged/reset. Lead updated at actual observed arrival/comfort from previous recovery readiness, not elapsed offhours. Heating SAT max and pressurefloor. No claim of causal proof or expected15-25%gain.',next='Only after passing screen prepare six versioned Kaggle packages with this exact model. Each upload needs user approval; no automatic CMA or leaderboard submit.'))
    print('V2_14_JOBS_LOCKED')
if __name__=='__main__':main()

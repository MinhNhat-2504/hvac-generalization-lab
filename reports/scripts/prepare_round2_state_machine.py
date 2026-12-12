import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_20261205'
def main():
    assert not (OUT/'intervention_plan.json').exists()
    climate=b.read(b.REPO/'experiments/round2/climate_setback_20261205/intervention_plan.json');cases=climate['screen'];old=b.read(b.OUT/'plan.json')
    ablation=[next(c for c in cases if c['weather']==w) for w in ('singapore_7','phoenix_4')]
    b.write(OUT/'plan.json',old)
    tasks=[dict(cases[0],group='integration',arm=a,steps=48) for a in ('V12','combined','retain','fixed')]+[dict(c,group='screen',arm='combined',steps=8640) for c in cases]+[dict(c,group='screen',arm=a,steps=8640) for a in ('retain','fixed') for c in ablation]
    names=['reports/scripts/round2_state_machine.py','reports/scripts/run_round2_state_machine.py']
    b.write(OUT/'intervention_plan.json',dict(status='locked_before_rollouts',screen=cases,ablation=ablation,tasks=tasks,code_sha256={n:b.sha(b.REPO/n) for n in names},parameters=dict(off_margin_K=5,weekend_margin_K=8,safety_release_margin_K=2,safety_min_steps=12,initial_recovery_steps=24,learned_recovery_bounds=[12,48]),criteria='Primary10: >=1%meanloss improvement;meancomfort<=ref1.02+1e-6;eachbuildingmeanloss<=ref1.02+1e-6; report eachcase/morning/occupied-energy. No automatic export or parameter search.',mechanism='combined fresh OCCUPIED core + causal learned lead;retain keeps core across entries but never updates during OFF;fixed fresh core with constant2h lead. Two warm-case ablations cannot by themselves prove original wrapper windup.',limitations='Uses V12 by composition ONLY occupied. Not an entirely new occupied law; no edge tracking/occupied airflow changes yet. No exact holiday knowledge. Minimum water setpoint may still burn standby gas. Exposed cases, no independent test.'))
    print('STATE_MACHINE_18_JOBS_LOCKED')
if __name__=='__main__':main()

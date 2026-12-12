import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/climate_setback_20261205'
def main():
    assert not (OUT/'intervention_plan.json').exists(),'Do not overwrite locked plan'
    old=b.read(b.OUT/'plan.json');groups={}
    for c in old['training']:groups.setdefault(c['weather'].split('_')[0],[]).append(c)
    cases=[]
    for climate,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda c:(c['building'],c['weather']));cases.extend([rows[0],rows[-1]])
    assert len(cases)==10 and len({(v['building'],v['weather']) for v in cases})==10
    b.write(OUT/'plan.json',old)
    paths=['reports/scripts/round2_climate_setback.py','reports/scripts/run_round2_climate_setback.py']
    tasks=[dict(cases[0],group='integration',arm=a,steps=48) for a in ('V12','combined')]+[dict(c,group='screen',arm='combined',steps=8640) for c in cases]
    b.write(OUT/'intervention_plan.json',dict(status='locked_before_rollouts',screen=cases,tasks=tasks,code_sha256={p:b.sha(b.REPO/p) for p in paths},selection='Within each of five climate groups, first and last sorted building/weather; outcome-independent rule on ALREADY EXPOSED training. No cherry picking or independent claim.',parameters=dict(history_max_steps=288,minimum_history_steps=24,mean_oat_min_K=291.15,current_oat_min_K=288.15,room_lower_margin_K=.5,room_upper_margin_K=2.,protected_prestart_steps=36),gates='Mean loss >=1% reduction; mean comfort <=ref*1.02+1e-6; every case and building mean loss <=ref*1.02+1e-6; actual interventions; all mornings retained.',resource='One CPU worker; 1.25 GiB available admission; cached V12 full references; no competing campaign jobs.',leaderboard=dict(checked_on='2026-12-05',source='Kaggle CLI leaderboard --show, first page',top1=dict(team='susuky',score=.00837),top8=dict(team='FDKA',score=.00864),V12=.01823,qualification='Rank8 prize eligibility not independently verified; public ranks and final private ranking can differ.')))
    print('CLIMATE_SETBACK_TEN_CASES_LOCKED')
if __name__=='__main__':main()

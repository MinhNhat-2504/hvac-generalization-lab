"""Audit both gas measurements before locking the next intervention."""
import csv,json,time
import energy_campaign_worker as b
GAS=b.REPO/'experiments/round2/gas_campaign_20261205'
OUT=b.REPO/'experiments/round2/gas_screen_20261205'
def main():
    cases=b.read(GAS/'plan.json')['screen'];summary=[]
    for c in cases:
        t=dict(c,group='gas',arm='V12',steps=8640);stem=GAS/'jobs'/b.key(t)
        d=b.read(stem.with_suffix('.gas.json'));assert d['status']=='complete_verified' and d['scalar_parity_steps']==8640
        assert b.sha(stem.with_suffix('.gas.csv'))==d['trace_sha256']
        with stem.with_suffix('.gas.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==8640
        for r in rows:
            coil,shell,store,burn=[float(r[x]) for x in ('coil_heat_w','shell_loss_w','tank_storage_w','burner_w')]
            assert abs(burn-coil-shell-store)<1e-6+1e-10*abs(burn)
        k=d['kwh'];assert abs(k['coil_heat_w']+k['shell_loss_w']+k['tank_storage_w']-k['burner_w'])<1e-6
        summary.append(dict(case=c,kwh=k,shell_fraction=k['shell_loss_w']/k['burner_w'],trace_sha256=d['trace_sha256']))
    assert all(v['shell_fraction']<.05 for v in summary),'Reconsider design: shell unexpectedly large'
    b.write(GAS/'review.json',dict(status='complete_verified',cases=summary,conclusion='Coil draw dominates these two cases. Gross charge/discharge are NOT additional gas; signed storage reconciles burner. Prioritize avoiding cooling/reheat and guarded flow, with small water reset and recovery protection.',scope='Read-only private diagnostics, not controller input; exposed two-case evidence only.'))
    plan=b.read(GAS/'plan.json');b.write(OUT/'plan.json',plan)
    code=['reports/scripts/round2_gas_policy.py','reports/scripts/run_round2_gas_screen.py']
    tasks=[dict(c,group='integration',arm=a,steps=48) for a in ('V12','combined') for c in cases]+[dict(c,group='screen',arm='combined',steps=8640) for c in cases]
    lock=dict(status='locked_before_candidate_rollouts',locked_at=time.time(),gas_review_sha256=b.sha(GAS/'review.json'),screen=cases,tasks=tasks,code_sha256={n:b.sha(b.REPO/n) for n in code},primary='combined',parameters=dict(heating_flow_multiplier=.85,water_normalized_reset=.2,sat_raise_K=1.,prestart_hours=[1.,3.],cold_guard_K=.3,hot_guard_K=.5),gates=dict(mean_loss_change_percent_max=-1.,mean_comfort_relative_max=1.02,each_case_loss_relative_max=1.02,absolute_tolerance=1e-6,actual_commands_changed=True),scope='Two exposed cases only. V12 references cached full traces. No automatic A30/B9, new-building claim or notebook export. No offhours rest; V12 PI/hold preserved except causal prestart gate.')
    if (OUT/'intervention_plan.json').exists():raise RuntimeError('Already locked; do not overwrite')
    b.write(OUT/'intervention_plan.json',lock);print('GAS_AUDIT_AND_INTERVENTION_LOCKED')
if __name__=='__main__':main()

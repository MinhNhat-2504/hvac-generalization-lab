"""Review for H3 new-building confirmation (27 generated cases) vs V12. Criterion: mean <= -1% AND every case <= +25%. Writes review.json."""
import json, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'; O = R2 / 'v13cand_h3_confirm_20261206'
phase = 'confirm'
plan = json.loads((O / 'plan.json').read_text())
cases = plan['cases']
DEPLOY = ('building_2026120400', 'building_2026120401', 'building_2026120404')
def loss(p):
    d = pd.read_csv(p); return float(d[['comfort', 'energy', 'carbon']].values.sum()), d
rows = []
for c in cases:
    k = f"{c['building']}__{c['weather']}"
    job = O / 'h3_half_integral/jobs' / f'screen__{k}__combined.csv'
    if not job.exists(): rows.append(dict(case=k, status='missing')); continue
    refp = (R2 / f'energy_campaign_20261205/jobs/B_exposed_regression__{k}__V12.csv') if c['building'] in DEPLOY else (O / 'v12_reference/jobs' / f'screen__{k}__V12.csv')
    if not refp.exists(): rows.append(dict(case=k, status='no_v12_yet')); continue
    ref, rd = loss(refp); cand, cd = loss(job)
    assert len(rd) == 8640 and len(cd) == 8640, k
    row = dict(case=k, v12=round(ref, 3), h3=round(cand, 3), change_percent=round(100 * (cand / ref - 1), 3),
               d_comfort=round(float(cd.comfort.sum() - rd.comfort.sum()), 3),
               d_energy_carbon=round(float((cd.energy.sum() + cd.carbon.sum()) - (rd.energy.sum() + rd.carbon.sum())), 3))
    st = job.with_suffix('.states.json')
    if st.exists():
        L = [u['new'] for u in json.loads(st.read_text())['lead_updates']]
        row['lead_mean'] = round(sum(L) / max(1, len(L)), 1)
    rows.append(row)
done = [r for r in rows if 'change_percent' in r]
tr = sum(r['v12'] for r in done); tc = sum(r['h3'] for r in done)
out = dict(phase=phase, n=len(cases), complete=len(done),
           mean_loss_change_percent=round(100 * (tc / tr - 1), 3) if done else None,
           worst_case=max(done, key=lambda r: r['change_percent'])['case'] if done else None,
           worst_change_percent=max(r['change_percent'] for r in done) if done else None,
           cases_over_5pct=[r['case'] for r in done if r['change_percent'] > 5],
           cases_over_25pct=[r['case'] for r in done if r['change_percent'] > 25],
           stopped_early=(O / f'stopped_{phase}.json').exists(), rows=rows)
out['passed'] = bool(out['complete'] == out['n'] and out['mean_loss_change_percent'] <= -1 and not out['cases_over_25pct'])
out['comfort_worse_cases'] = int(sum(r['d_comfort'] > 0 for r in done)); out['energy_carbon_lower_cases'] = int(sum(r['d_energy_carbon'] < 0 for r in done))
out.update(uploads=0, leaderboard_submitted=False)
(O / 'review.json').write_text(json.dumps(out, indent=2))
for r in rows: print(r)
print(phase.upper(), f"{out['complete']}/{out['n']}", 'mean', out['mean_loss_change_percent'], 'worst', out['worst_case'], out['worst_change_percent'], 'over5', out['cases_over_5pct'], 'over25', out['cases_over_25pct'], 'passed', out['passed'])

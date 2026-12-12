"""Review for v13cand_h4: dev (30 training) and confirm (27 generated-building) phases vs V12. Writes dev_review.json / confirm_review.json.
Usage: python review_v13cand_h4.py dev|confirm. Loss = episode sum of weighted comfort+energy+carbon."""
import json, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'; O = R2 / 'v13cand_h4_20261206'
phase = sys.argv[1]; assert phase in ('dev', 'confirm')
plan = json.loads((O / 'plan.json').read_text())
cases = plan['dev_cases'] if phase == 'dev' else plan['confirm_cases']
def loss(p):
    d = pd.read_csv(p); return float(d[['comfort', 'energy', 'carbon']].values.sum()), d
rows = []
for c in cases:
    k = f"{c['building']}__{c['weather']}"
    job = O / 'h4_post_arrival_lead/jobs' / f'screen__{k}__combined.csv'
    if not job.exists(): rows.append(dict(case=k, status='missing')); continue
    ref, rd = loss(R2 / f'baselines_20261202_v2/results/training/{k}__V12.csv'); cand, cd = loss(job)
    row = dict(case=k, v12=round(ref, 3), h4=round(cand, 3), change_percent=round(100 * (cand / ref - 1), 3),
               d_comfort=round(cd.comfort.sum() - rd.comfort.sum(), 3),
               d_energy_carbon=round((cd.energy.sum() + cd.carbon.sum()) - (rd.energy.sum() + rd.carbon.sum()), 3))
    h3 = R2 / f'v13cand_h3_20261206/h3_half_integral/jobs/screen__{k}__combined.csv'
    if h3.exists(): row['H3_change_percent'] = round(100 * (loss(h3)[0] / ref - 1), 3)
    st = job.with_suffix('.states.json')
    if st.exists():
        L = [u['new'] for u in json.loads(st.read_text())['lead_updates']]
        row['lead_mean'] = round(sum(L) / max(1, len(L)), 1)
    rows.append(row)
done = [r for r in rows if 'change_percent' in r]
tr = sum(r['v12'] for r in done); tc = sum(r['h4'] for r in done)
out = dict(phase=phase, n=len(cases), complete=len(done),
           mean_loss_change_percent=round(100 * (tc / tr - 1), 3) if done else None,
           worst_case=max(done, key=lambda r: r['change_percent'])['case'] if done else None,
           worst_change_percent=max(r['change_percent'] for r in done) if done else None,
           cases_over_5pct=[r['case'] for r in done if r['change_percent'] > 5],
           stopped_early=(O / f'stopped_{phase}.json').exists(), rows=rows)
out[f'{phase}_passed'] = bool(out['complete'] == out['n'] and out['mean_loss_change_percent'] <= -1 and not out['cases_over_5pct'])
out.update(uploads=0, leaderboard_submitted=False)
(O / f'{phase}_review.json').write_text(json.dumps(out, indent=2))
for r in rows: print(r)
print(phase.upper(), f"{out['complete']}/{out['n']}", 'mean', out['mean_loss_change_percent'], 'worst', out['worst_case'], out['worst_change_percent'], 'over5', out['cases_over_5pct'], 'passed', out[f'{phase}_passed'])

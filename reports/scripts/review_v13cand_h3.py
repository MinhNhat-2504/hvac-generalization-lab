"""Gate (10 cases) + holdout (20 training cases) review for v13cand_h3. Loss = episode sum of weighted comfort+energy+carbon."""
import json, sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'; O = R2 / 'v13cand_h3_20261206'
plan = json.loads((O / 'plan.json').read_text())
def loss(path):
    d = pd.read_csv(path); return float(d[['comfort', 'energy', 'carbon']].values.sum()), d
def block(cases):
    rows = []
    for c in cases:
        k = f"{c['building']}__{c['weather']}"
        job = O / 'h3_half_integral/jobs' / f'screen__{k}__combined.csv'
        if not job.exists(): rows.append(dict(case=k, status='missing')); continue
        ref, rd = loss(R2 / f'baselines_20261202_v2/results/training/{k}__V12.csv'); cand, cd = loss(job)
        row = dict(case=k, v12=round(ref, 3), h3=round(cand, 3), change_percent=round(100 * (cand / ref - 1), 3),
                   d_comfort=round(cd.comfort.sum() - rd.comfort.sum(), 3), d_energy_carbon=round((cd.energy.sum() + cd.carbon.sum()) - (rd.energy.sum() + rd.carbon.sum()), 3))
        cj = R2 / f'morning_abc_20261205/C/jobs/screen__{k}__combined.csv'
        if cj.exists(): row['C_change_percent'] = round(100 * (loss(cj)[0] / ref - 1), 3)
        rows.append(row)
    done = [r for r in rows if 'change_percent' in r]
    tot_ref = sum(r['v12'] for r in done); tot = sum(r['h3'] for r in done)
    return dict(n=len(cases), complete=len(done), mean_loss_change_percent=round(100 * (tot / tot_ref - 1), 3) if done else None,
                worst_case=max(done, key=lambda r: r['change_percent'])['case'] if done else None,
                worst_change_percent=max(r['change_percent'] for r in done) if done else None,
                cases_over_5pct=[r['case'] for r in done if r['change_percent'] > 5], rows=rows)
gate = block(plan['gate_cases']); hold = block(plan['holdout_training_cases'])
gate['passed'] = gate['complete'] == gate['n'] and gate['mean_loss_change_percent'] <= -1 and not gate['cases_over_5pct']
hold['passed'] = hold['complete'] == hold['n'] and hold['mean_loss_change_percent'] <= -1 and not hold['cases_over_5pct']
allc = block(plan['cases'])
out = dict(status='complete' if allc['complete'] == 30 else 'partial', gate=gate, holdout=hold,
           all30=dict(mean_loss_change_percent=allc['mean_loss_change_percent'], cases_over_5pct=allc['cases_over_5pct']),
           v13_candidate=bool(gate['passed'] and hold['passed']), uploads=0, leaderboard_submitted=False)
(O / 'review.json').write_text(json.dumps(out, indent=2))
for name, b in (('GATE', gate), ('HOLDOUT', hold)):
    print(name, f"{b['complete']}/{b['n']}", 'mean', b['mean_loss_change_percent'], 'worst', b['worst_case'], b['worst_change_percent'], 'over5', b['cases_over_5pct'], 'passed', b.get('passed'))
print('ALL30', out['all30'], 'V13_CANDIDATE', out['v13_candidate'])

"""Paper assets for the H3 new-building confirmation (27 generated cases vs V12).

Reads experiments/round2/v13cand_h3_confirm_20261206/review.json (written by review_v13cand_h3_confirm.py)
and the frozen traces, then writes into reports/paper_round2_neurips_draft/:
  figures_draft_20261206/h3_newbuilding_split.{pdf,png,csv}
  newbuilding_macros.tex   (\\NBabstract, \\NBledger, \\NBconclusion, \\NBlimit)
  newbuilding_results.tex  (paragraph + table + figure, or a one-line pending note)
Until all 27 cases are complete the TeX files say 'in progress'; --preview still draws the partial figure.
No rollouts, no tuning: numbers come only from completed traces and the locked criterion
(mean loss change <= -1% AND every case <= +25%)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'
O = R2 / 'v13cand_h3_confirm_20261206'
PAPER = REPO / 'reports/paper_round2_neurips_draft'
FIG = PAPER / 'figures_draft_20261206'
PREVIEW = '--preview' in sys.argv
DEPLOY = ('building_2026120400', 'building_2026120401', 'building_2026120404')
COHORT = {'holdout_deployment_gate_20261204': 'Deployment', 'holdout_structural_transfer_20261204': 'Structural',
          'holdout_headroom_transfer_20261205': 'Headroom'}
COLS = ['comfort', 'energy', 'carbon']

plan = json.loads((O / 'plan.json').read_text())
rev = json.loads((O / 'review.json').read_text())
status = json.loads((O / 'status.json').read_text())


def refpath(k, b):
    if b in DEPLOY: return R2 / f'energy_campaign_20261205/jobs/B_exposed_regression__{k}__V12.csv'
    return O / 'v12_reference/jobs' / f'screen__{k}__V12.csv'


def parity():
    """Rerun V12 on building_2026120400/denver_7 must match the cached full trace exactly."""
    k = 'building_2026120400__denver_7'
    a, r = O / 'v12_reference/jobs' / f'screen__{k}__V12.csv', refpath(k, 'building_2026120400')
    if not a.exists(): return None
    A, R = pd.read_csv(a), pd.read_csv(r)
    c = COLS + ['occupancy']
    return bool(len(A) == len(R) == 8640 and float(np.abs(A[c].values - R[c].values).max()) == 0.0)


rows = []
for c in plan['cases']:
    b, w = c['building'], c['weather']; k = f'{b}__{w}'
    job = O / 'h3_half_integral/jobs' / f'screen__{k}__combined.csv'; ref = refpath(k, b)
    if not (job.exists() and ref.exists()): continue
    h, r = pd.read_csv(job), pd.read_csv(ref)
    assert len(h) == len(r) == 8640, k
    tot = r[COLS].values.sum()
    dc = 100 * (h.comfort.sum() - r.comfort.sum()) / tot
    de = 100 * ((h.energy + h.carbon).sum() - (r.energy + r.carbon).sum()) / tot
    rows.append(dict(case=k, cohort=COHORT[c['scenarios'].split('/')[-1]], label=f"B{b[-4:]} {w.replace('_', ' ').title()}",
                     v12=tot, h3=h[COLS].values.sum(), comfort_pct=dc, energy_carbon_pct=de, total_pct=dc + de))
df = pd.DataFrame(rows)
n_all = len(plan['cases'])
complete = len(df) == n_all and rev.get('complete') == n_all
par = parity()
print('complete', len(df), '/', n_all, 'parity', par, 'status', status.get('status'))
if len(df):
    chk = 100 * (df.h3.sum() / df.v12.sum() - 1)
    if rev.get('complete') == len(df): assert abs(chk - rev['mean_loss_change_percent']) < 1e-3, (chk, rev['mean_loss_change_percent'])

# ---------- figure ----------
if len(df) and (complete or PREVIEW):
    d = df.sort_values('total_pct').reset_index(drop=True)
    d.to_csv(FIG / 'h3_newbuilding_split.csv', index=False)
    C_EC, C_CF, INK = '#257de0', '#f47230', '#2b2b2b'
    MARK = {'Deployment': 'D', 'Structural': 'S', 'Headroom': 'H'}
    plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    for i, row in d.iterrows():
        pos = neg = 0.0
        for val, col in ((row.energy_carbon_pct, C_EC), (row.comfort_pct, C_CF)):
            base = pos if val >= 0 else neg
            ax.bar(i, val, 0.72, bottom=base, color=col, edgecolor='white', linewidth=0.6)
            if val >= 0: pos += val
            else: neg += val
    ax.scatter(np.arange(len(d)), d.total_pct, s=14, color=INK, zorder=3, edgecolor='white', linewidth=0.6)
    ax.axhline(0, color='#9a9a9a', linewidth=0.6)
    ax.axhline(5, color='#9a9a9a', linewidth=0.7, linestyle=(0, (1, 2)))
    ax.text(-0.4, 5.6, '+5%', ha='left', va='bottom', fontsize=7, color=INK)
    top = max(d[['total_pct']].values.max(), (d.comfort_pct.clip(lower=0) + d.energy_carbon_pct.clip(lower=0)).max())
    if top > 18:
        ax.axhline(25, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.text(-0.4, 25.6, '+25% case bound', ha='left', va='bottom', fontsize=7, color=INK)
    ax.set_xticks(np.arange(len(d)))
    ax.set_xticklabels([f'{l} ({MARK[c]})' for l, c in zip(d.label, d.cohort)], rotation=60, ha='right', fontsize=6.5)
    ax.set_ylabel('Loss change vs V12\n(% of case V12 loss)')
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.5); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=C_EC, label='Energy + carbon'), Patch(color=C_CF, label='Comfort'),
                       Line2D([], [], marker='o', color='none', markerfacecolor=INK, markersize=4.5, label='Total')],
              loc='upper left', bbox_to_anchor=(0.0, 1.12), frameon=False, ncol=3)
    if not complete:
        ax.set_title(f'PREVIEW: {len(d)} of {n_all} cases (not for the paper)', fontsize=7.5, loc='right', color='#b00020')
    fig.tight_layout()
    name = 'h3_newbuilding_split' + ('' if complete else '_PREVIEW')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    print('figure', name)


# ---------- TeX ----------
def pct(x, signed=True):
    s = f'{x:+.2f}' if signed else f'{x:.2f}'
    return ('$' + s + '\\%$') if x < 0 else (s + '\\%')


def word(i):
    return ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][i] if i <= 10 else str(i)


def esc(k):
    b, w = k.split('__'); return f"B{b[-4:]}/{w.replace('_', chr(92) + '_').title()}"


macros, body = {}, ''
stopped = status.get('status') in ('stopped_rule', 'parity_failed')
if par is False or status.get('status') == 'parity_failed':
    macros = dict(NBabstract='A planned check on nine new buildings was voided because a rerun V12 reference did not reproduce exactly.',
                  NBledger='Void: V12 rerun parity failed', NBconclusion='', NBlimit='')
    body = '% parity failed: no new-building comparison reported\n'
elif complete or stopped:
    mean = 100 * (df.h3.sum() / df.v12.sum() - 1); worst = df.loc[df.total_pct.idxmax()]
    over5 = df[df.total_pct > 5].sort_values('total_pct', ascending=False); over25 = df[df.total_pct > 25]
    cw, ecl = int((df.comfort_pct > 0).sum()), int((df.energy_carbon_pct < 0).sum())
    tail_comfort = int((over5.comfort_pct > over5.energy_carbon_pct).sum())  # comfort term larger than energy+carbon term
    passed = bool(complete and mean <= -1 and over25.empty)
    n = len(df)
    if stopped and not complete:
        verdict = (f'The run stopped at {n} of {n_all} cases when {esc(worst.case)} reached {pct(worst.total_pct)}, above the +25\\% catastrophe bound, so H3 fails.')
        macros['NBabstract'] = f'On new buildings H3 fails a loose +25\\% case bound ({esc(worst.case)} {pct(worst.total_pct)}).'
        macros['NBledger'] = f'Fail; stopped at {n} of {n_all}, {esc(worst.case)} {pct(worst.total_pct)}'
    elif passed:
        verdict = (f'H3 meets the criterion: mean loss changes by {pct(mean)} and the worst case is {esc(worst.case)} at {pct(worst.total_pct)}. '
                   f'{word(len(over5)).capitalize()} of {n} cases still exceed +5\\%, so H3 would also have failed the stricter training-case rule here.' if len(over5) else
                   f'H3 meets the criterion: mean loss changes by {pct(mean)}, the worst case is {esc(worst.case)} at {pct(worst.total_pct)}, and no case exceeds +5\\%.')
        macros['NBabstract'] = (f'On 27 cases from nine generated buildings not used in its design, H3 lowers mean loss by {abs(mean):.2f}\\%'
                                + (f', but {word(len(over5))} cases still regress by more than 5\\%' if len(over5) else ' with no case above +5\\%')
                                + ', and the gain comes mainly from high-loss Fairbanks cases.')
        macros['NBledger'] = f'Pass; {pct(mean)}, worst {pct(worst.total_pct)}, {len(over5)} cases $>+5\\%$'
    else:
        verdict = (f'H3 fails the criterion: mean loss changes by {pct(mean)} (required $\\le-1\\%$), with the worst case {esc(worst.case)} at {pct(worst.total_pct)} '
                   f'and {len(over5)} of {n} cases above +5\\%. The mean gain seen on training buildings does not transfer to these buildings.')
        macros['NBabstract'] = (f'On 27 cases from nine generated buildings not used in its design, the mean gain does not transfer '
                                f'({pct(mean)}; {len(over5)} cases above +5\\%).')
        macros['NBledger'] = f'Fail; {pct(mean)}, worst {pct(worst.total_pct)}, {len(over5)} cases $>+5\\%$'
    macros['NBconclusion'] = ('On nine new buildings the pooled mean gain holds narrowly, carried by high-loss Fairbanks cases, and per-case regressions remain.' if passed
                              else 'On nine new buildings H3 does not meet even a mean criterion with a loose case bound.')
    macros['NBlimit'] = ('The nine generated buildings were not used to design the carry-over branch, but they reuse the training climate labels, and three of them served as a regression set for the earlier outside-hours rest candidate.')
    # climate mix: pooled change per weather file and its share of V12 loss; unweighted average of case changes
    df['wx'] = df.case.str.split('__').str[1]
    wx = {w: (100 * (g.h3.sum() / g.v12.sum() - 1), g.v12.sum() / df.v12.sum()) for w, g in df.groupby('wx')}
    lo, hi = min(wx, key=lambda w: wx[w][0]), max(wx, key=lambda w: wx[w][0])
    nm = lambda w: w.replace('_', chr(92) + '_').title()
    mixnote = (f'The pooled change is weighted by loss: {nm(lo)} cases carry {100 * wx[lo][1]:.0f}\\% of V12 loss and change by {pct(wx[lo][0])}, '
               f'whereas {nm(hi)} cases change by {pct(wx[hi][0])}; the unweighted average of case changes is {pct(df.total_pct.mean())} '
               f'(median {pct(df.total_pct.median())}). A leaderboard that averages episode losses rewards the pooled change, '
               f'so the expected gain depends on how much hidden-test loss comes from climates like {nm(lo)}.')
    print('mix', {k: (round(v[0], 2), round(v[1], 3)) for k, v in wx.items()}, 'unweighted', round(df.total_pct.mean(), 3))
    # per-cohort table
    tab = []
    for name in ('Deployment', 'Structural', 'Headroom'):
        g = df[df.cohort == name]
        if g.empty: continue
        gw = g.loc[g.total_pct.idxmax()]
        tab.append(f"{name} & {g.case.str.split('__').str[0].nunique()} & {len(g)} & {pct(100 * (g.h3.sum() / g.v12.sum() - 1))} & {esc(gw.case)} ({pct(gw.total_pct)}) & {int((g.total_pct > 5).sum())}\\\\")
    tab.append(f"\\midrule All & {df.case.str.split('__').str[0].nunique()} & {n} & {pct(mean)} & {esc(worst.case)} ({pct(worst.total_pct)}) & {len(over5)}\\\\")
    body = (
        '\\paragraph{New buildings.} Before any H3 rollout on them, we reserved 27 cases from nine generated buildings in three cohorts '
        '(Table~\\ref{tab:newbld}), each run with three training weather files. The pass rule asks a mean question: mean loss must fall by at least 1\\%, '
        'and no case may exceed V12 by more than 25\\%. This looser case bound was set after H3 failed the 5\\% rule on training cases '
        '(Appendix~\\ref{app:ledger}). Cached V12 traces for these buildings were truncated; three buildings use full traces from an earlier campaign, and V12 was rerun on the other six with the same worker and seed'
        + ('; a rerun on one of the three reproduced its full trace exactly. ' if par else '. ')
        + verdict + ' '
        + mixnote + ' '
        + f'Energy-plus-carbon falls in {ecl} of {n} cases and comfort worsens in {cw}'
        + (((f'; all {word(len(over5))} cases above +5\\% are comfort-driven' if tail_comfort == len(over5)
              else f'; {word(tail_comfort)} of the {word(len(over5))} cases above +5\\% are comfort-driven') + ' (Figure~\\ref{fig:newbld}).')
           if len(over5) else ' (Figure~\\ref{fig:newbld}).')
        + '\n\n\\begin{table}[t]\n\\centering\\small\n'
        '\\caption{H3 versus V12 on nine generated buildings not used to design H3 (three weather files each). Mean loss change is the change in summed episode loss. '
        'Pass rule: mean $\\le-1\\%$ and every case $\\le+25\\%$.}\n\\label{tab:newbld}\n'
        '\\begin{tabular}{lrrrlr}\\toprule\n'
        'Cohort & Buildings & Cases & Mean loss change & Worst case & Cases $>+5\\%$\\\\\\midrule\n'
        + '\n'.join(tab) + '\\bottomrule\n\\end{tabular}\n\\end{table}\n\n'
        '\\begin{figure}[t]\n\\centering\\includegraphics[width=\\linewidth]{figures_draft_20261206/h3_newbuilding_split.pdf}\n'
        '\\caption{H3 versus V12 on the 27 new-building cases, sorted by total change; bars and dots as in Figure~\\ref{fig:h3split}. '
        'Letters give the cohort: D deployment, S structural, H headroom. Values are tabulated in the accompanying CSV.}\n'
        '\\label{fig:newbld}\n\\end{figure}\n')
    print('mean', round(mean, 3), 'worst', worst.case, round(worst.total_pct, 3), 'over5', len(over5), 'passed', passed)
else:
    macros = dict(NBabstract='All results are on training data; new-building validation is in progress.',
                  NBledger='In progress', NBconclusion='', NBlimit='')
    body = '% new-building confirmation in progress; regenerate with reports/scripts/paper_h3_newbuilding.py\n'

(PAPER / 'newbuilding_macros.tex').write_text(
    '% generated by reports/scripts/paper_h3_newbuilding.py; do not edit\n'
    + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()), encoding='utf-8', newline='\n')
(PAPER / 'newbuilding_results.tex').write_text('% generated by reports/scripts/paper_h3_newbuilding.py; do not edit\n' + body,
                                              encoding='utf-8', newline='\n')
print(json.dumps(macros, indent=1))

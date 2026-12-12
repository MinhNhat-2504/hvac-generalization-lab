"""Figure + table: occupied comfort loss by time since arrival, V12 vs fresh core (B) vs carried core (C) vs C+hold cleared (H1).
Data: frozen traces (V12 cached reference, morning_abc B/C, hold_screen2 H1). Writes PDF/PNG/CSV next to the paper draft."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'
OUT = REPO / 'reports/paper_round2_neurips_draft/figures_draft_20261206'
OUT.mkdir(parents=True, exist_ok=True)
CASES = ['building_train_8__phoenix_4', 'building_train_8__singapore_7', 'building_train_1__singapore_8', 'building_train_1__atlanta_2']
SERIES = [('V12', '#257de0'), ('B: fresh core', '#f47230'), ('C: carried core', '#00b894'), ('H1: C + hold cleared', '#f2a600')]
PERIODS = ['0–2 h', '2–6 h', '≥6 h']

def paths(k):
    return {'V12': R2 / f'baselines_20261202_v2/results/training/{k}__V12.csv',
            'B: fresh core': R2 / f'morning_abc_20261205/B/jobs/screen__{k}__combined.csv',
            'C: carried core': R2 / f'morning_abc_20261205/C/jobs/screen__{k}__combined.csv',
            'H1: C + hold cleared': R2 / f'hold_screen2_20261206/h1_clear_hold/jobs/screen__{k}__combined.csv'}

rows = []
for k in CASES:
    occ = (pd.read_csv(paths(k)['V12']).occupancy > 0).values
    since, c = [], -1
    for o in occ:
        c = c + 1 if o else -1; since.append(c)
    since = np.array(since)
    masks = [(since >= 0) & (since < 24), (since >= 24) & (since < 72), since >= 72]
    for name, p in paths(k).items():
        d = pd.read_csv(p); e = d.comfort.values
        total = d[['comfort', 'energy', 'carbon']].values.sum()
        for per, m in zip(PERIODS, masks):
            rows.append(dict(case=k.split('__')[1], controller=name, period=per, comfort_loss=float(e[m].sum()), episode_loss=float(total)))
df = pd.DataFrame(rows)
df.to_csv(OUT / 'carryover_by_period.csv', index=False)

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, len(CASES), figsize=(7.0, 2.3), sharey=True)
w = 0.2
for ax, k in zip(axes, CASES):
    case = k.split('__')[1]
    for i, (name, col) in enumerate(SERIES):
        vals = [df[(df.case == case) & (df.controller == name) & (df.period == p)].comfort_loss.item() for p in PERIODS]
        ax.bar(np.arange(3) + (i - 1.5) * w, vals, w * 0.9, color=col, label=name, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(PERIODS)
    ax.set_title(case.replace('_', ' ').title(), fontsize=8)
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel('Occupied comfort loss\n(weighted, episode sum)')
fig.supxlabel('Time since occupants arrive', fontsize=8)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
fig.savefig(OUT / 'carryover_by_period.pdf', bbox_inches='tight'); fig.savefig(OUT / 'carryover_by_period.png', dpi=200, bbox_inches='tight')
import sys; sys.stdout.reconfigure(encoding="utf-8"); print(df.pivot_table(index=['case', 'controller'], columns='period', values='comfort_loss').round(1))

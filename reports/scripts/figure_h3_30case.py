"""Figure: H3 vs V12 on all 30 training cases. Stacked change split into comfort and energy+carbon (percent of case V12 loss), dot = total.
Data: frozen traces (V12 cached references, v13cand_h3_20261206 jobs). Writes PDF/PNG/CSV next to the paper draft."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'
OUT = REPO / 'reports/paper_round2_neurips_draft/figures_draft_20261206'
plan = json.loads((R2 / 'v13cand_h3_20261206/plan.json').read_text())
gate = {f"{c['building']}__{c['weather']}" for c in plan['gate_cases']}
rows = []
for c in plan['cases']:
    k = f"{c['building']}__{c['weather']}"
    r = pd.read_csv(R2 / f'baselines_20261202_v2/results/training/{k}__V12.csv')
    h = pd.read_csv(R2 / f'v13cand_h3_20261206/h3_half_integral/jobs/screen__{k}__combined.csv')
    ref = r[['comfort', 'energy', 'carbon']].values.sum()
    dc = 100 * (h.comfort.sum() - r.comfort.sum()) / ref
    de = 100 * ((h.energy + h.carbon).sum() - (r.energy + r.carbon).sum()) / ref
    b, w = k.split('__')
    rows.append(dict(case=k, label=f"B{b.split('_')[-1]} {w.replace('_', ' ').title()}", block='gate' if k in gate else 'other',
                     comfort_pct=dc, energy_carbon_pct=de, total_pct=dc + de))
df = pd.DataFrame(rows).sort_values('total_pct').reset_index(drop=True)
df.to_csv(OUT / 'h3_30case_split.csv', index=False)

C_EC, C_CF, INK = '#257de0', '#f47230', '#2b2b2b'
plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(7.0, 2.7))
x = np.arange(len(df)); w = 0.72
for i, row in df.iterrows():
    # Stack from zero, each component in its own direction, with a 2px-ish white gap via edgecolor.
    pos, neg = 0.0, 0.0
    for val, col in ((row.energy_carbon_pct, C_EC), (row.comfort_pct, C_CF)):
        base = pos if val >= 0 else neg
        ax.bar(i, val, w, bottom=base, color=col, edgecolor='white', linewidth=0.6)
        if val >= 0: pos += val
        else: neg += val
ax.scatter(x, df.total_pct, s=14, color=INK, zorder=3, edgecolor='white', linewidth=0.6)
ax.axhline(0, color='#9a9a9a', linewidth=0.6)
ax.axhline(5, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
ax.text(-0.4, 5.6, '+5% case bound', ha='left', va='bottom', fontsize=7, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([l + ('*' if b == 'gate' else '') for l, b in zip(df.label, df.block)], rotation=60, ha='right', fontsize=6.5)
ax.set_ylabel('Loss change vs V12\n(% of case V12 loss)')
ax.grid(axis='y', color='#e5e5e5', linewidth=0.5); ax.set_axisbelow(True)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=C_EC, label='Energy + carbon'), Patch(color=C_CF, label='Comfort'),
                   Line2D([], [], marker='o', color='none', markerfacecolor=INK, markersize=4.5, label='Total')],
          loc='upper left', bbox_to_anchor=(0.0, 1.12), frameon=False, ncol=3)
fig.tight_layout()
fig.savefig(OUT / 'h3_30case_split.pdf', bbox_inches='tight'); fig.savefig(OUT / 'h3_30case_split.png', dpi=200, bbox_inches='tight')
print(df[['label', 'block', 'comfort_pct', 'energy_carbon_pct', 'total_pct']].round(2).to_string())
print('comfort worse', (df.comfort_pct > 0).sum(), 'E+C lower', (df.energy_carbon_pct < 0).sum(), 'over5', (df.total_pct > 5).sum())

"""Figures and tabulated values for the release-audit paper draft (reports/paper_round2_release_audit).

Reads only completed, locked review files:
  experiments/round2/elreyleon_guards_20261208/review.json   (dev: 39 exposed new-building cases)
  experiments/round2/elreyleon_p6_20261208/review.json        (P6: 18 fresh cases)
  experiments/round2/release_audit_20261208/cases/*/summary.json
Writes figures/insurance.pdf (+ .csv) and macros.tex with every number quoted in the text.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
R2 = REPO / 'experiments/round2'
PAPER = REPO / 'reports/paper_round2_release_audit'
FIG = PAPER / 'figures'
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    dev = load(R2 / 'elreyleon_guards_20261208/review.json')
    p6 = load(R2 / 'elreyleon_p6_20261208/review.json')
    assert dev['status'] == 'complete' and dev['selected'] == 'g_m1_r2' and p6['passed'] is True
    rows = []
    for c in dev['arms']['g_m1_r2']['cases']:
        rows.append(dict(set='dev', building=c['building'], weather=c['weather'],
                         elreyleon=100 * (c['elreyleon'] / c['hot_loop'] - 1), guarded=c['change_vs_hot_loop_pct']))
    for c in p6['cases']:
        rows.append(dict(set='P6', building=c['building'], weather=c['weather'],
                         elreyleon=c['elreyleon_change_pct'], guarded=c['change_pct']))
    with (FIG / 'insurance.csv').open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
    fig, ax = plt.subplots(figsize=(5.5, 3.1))
    lo, hi = -16, 16
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls='--', zorder=1)
    ax.axhline(3, color=GRID, lw=1.6, zorder=0)
    ax.axvline(3, color=GRID, lw=1.6, zorder=0)
    ax.text(hi - 0.3, 3.3, 'per-case bound +3%', ha='right', va='bottom', color=MUTED, fontsize=7)
    for name, color, marker, label in (('dev', BLUE, 'o', 'Dev: 39 exposed new-building cases'),
                                       ('P6', ORANGE, '^', 'P6: 18 fresh cases')):
        g = [r for r in rows if r['set'] == name]
        ax.scatter([r['elreyleon'] for r in g], [r['guarded'] for r in g], s=22, marker=marker, color=color,
                   edgecolor='white', linewidth=0.8, label=label, zorder=3)
    for r in rows:
        tag = (r['building'][-4:], r['weather'])
        if tag in {('0550', 'denver_7'), ('0806', 'atlanta_4')}:
            ax.annotate(f"{tag[0]} {tag[1].replace('_', ' ')}", (r['elreyleon'], r['guarded']),
                        xytext=(-6, 9), textcoords='offset points', ha='right', fontsize=7, color=INK,
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, 8)
    ax.set_xlabel('Unchanged controller: loss change vs. reference (%)')
    ax.set_ylabel('Guarded (M1+R2) (%)')
    ax.text(-15.5, 6.6, 'above diagonal: guard costs', color=MUTED, fontsize=7)
    ax.text(5.5, -14.8, 'below diagonal: guard helps', color=MUTED, fontsize=7)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'insurance.pdf')
    fig.savefig(FIG / 'insurance.png', dpi=200)

    # audit numbers
    audit = {}
    for f in sorted((R2 / 'release_audit_20261208/cases').glob('*/summary.json')):
        s = load(f)
        coh = f.parent.name.split('__')[0]
        a = audit.setdefault(coh, dict(n=0, rel=0, false=0, events=0))
        a['n'] += 1
        a['rel'] += s['totals']['released_steps']
        a['false'] += s['totals']['false_release_steps']
        a['events'] += len(s['events'])
        a.setdefault('per_building', {}).setdefault(f.parent.name.split('__')[1], [0, 0])
        a['per_building'][f.parent.name.split('__')[1]][0] += s['totals']['false_release_steps']
        a['per_building'][f.parent.name.split('__')[1]][1] += s['totals']['released_steps']
    # 95% interval of the pooled false-release rate, resampling buildings (episodes of a building are correlated)
    import random as _r
    rng = _r.Random(20261209)
    ci = {}
    for coh, a in audit.items():
        b = list(a['per_building'].values())
        draws = []
        for _ in range(10000):
            s = [b[rng.randrange(len(b))] for _ in b]
            draws.append(100 * sum(x[0] for x in s) / max(1, sum(x[1] for x in s)))
        draws.sort()
        ci[coh] = (draws[249], draws[9749], len(b))
    arms = dev['arms']
    macros = {
        'AuditGateRel': f"{audit['gate']['rel']:,}", 'AuditGateFalse': audit['gate']['false'],
        'AuditGateRate': f"{100 * audit['gate']['false'] / audit['gate']['rel']:.2f}",
        'AuditTransRel': f"{audit['transfer27']['rel']:,}", 'AuditTransFalse': audit['transfer27']['false'],
        'AuditTransRate': f"{100 * audit['transfer27']['false'] / audit['transfer27']['rel']:.2f}",
        'AuditPfiveRel': f"{audit['p5']['rel']:,}", 'AuditPfiveFalse': audit['p5']['false'],
        'AuditPfiveRate': f"{100 * audit['p5']['false'] / audit['p5']['rel']:.2f}",
        'AuditEvents': sum(a['events'] for a in audit.values()),
        **{f'Audit{n}CI': f"{ci[c][0]:.2f}--{ci[c][1]:.2f}" for n, c in
           (('Gate', 'gate'), ('Trans', 'transfer27'), ('Pfive', 'p5'))},
        **{f'Audit{n}Bldg': ci[c][2] for n, c in (('Gate', 'gate'), ('Trans', 'transfer27'), ('Pfive', 'p5'))},
        'DevElrey': f"{dev['elreyleon_pooled_vs_hot_loop_pct']:.2f}",
        **{f'Dev{k}Pooled': f"{arms[a]['pooled_vs_hot_loop_pct']:.2f}" for k, a in
           (('Mone', 'g_m1'), ('Rone', 'g_m1_r1'), ('Rtwo', 'g_m1_r2'))},
        **{f'Dev{k}VsElrey': f"{arms[a]['pooled_vs_elreyleon_pct']:.2f}" for k, a in
           (('Mone', 'g_m1'), ('Rone', 'g_m1_r1'), ('Rtwo', 'g_m1_r2'))},
        **{f'Dev{k}Worst': f"{arms[a]['worst']['change_vs_hot_loop_pct']:.2f}" for k, a in
           (('Mone', 'g_m1'), ('Rone', 'g_m1_r1'), ('Rtwo', 'g_m1_r2'))},
        **{f'Dev{k}Tails': arms[a]['cases_worse_than_3pct'] for k, a in
           (('Mone', 'g_m1'), ('Rone', 'g_m1_r1'), ('Rtwo', 'g_m1_r2'))},
        'PsixGuard': f"{p6['pooled_vs_hot_loop_pct']:.2f}", 'PsixElrey': f"{p6['elreyleon_pooled_vs_hot_loop_pct']:.2f}",
        'PsixKfour': f"{p6['k4_2_pooled_vs_hot_loop_pct']:.2f}", 'PsixVsElrey': f"{p6['pooled_vs_elreyleon_pct']:.2f}",
        'PsixVsKfour': f"{p6['pooled_vs_k4_2_pct']:.2f}", 'PsixWorst': f"{p6['worst']['change_pct']:.2f}",
        'PsixElreyWorst': f"{p6['elreyleon_worst']['elreyleon_change_pct']:.2f}",
        'PsixLoboMin': f"{min(p6['leave_one_building_out_pct'].values()):.2f}",
        'PsixLoboMax': f"{max(p6['leave_one_building_out_pct'].values()):.2f}",
    }
    (PAPER / 'audit_macros.tex').write_text(
        ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()), encoding='utf-8')
    print(json.dumps(macros, indent=1))


if __name__ == '__main__':
    main()

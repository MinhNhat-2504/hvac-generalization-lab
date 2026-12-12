"""Figure: one false release, day 6 of transfer building 2026120550 / denver_7, zone VAV_30.

Reads experiments/round2/release_audit_20261208/denver_timeline/{unchanged,guarded}.csv (unchanged arm replayed with
per-step reward parity). Writes reports/paper_round2_release_audit/figures/denver_timeline.pdf (+ .csv excerpt).
"""
import csv
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'experiments/round2/release_audit_20261208/denver_timeline'
FIG = REPO / 'reports/paper_round2_release_audit/figures'
BLUE, ORANGE, INK, MUTED, GRID, OCC = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6', '#f2f2f2'
DAY = range(1440, 1440 + 288)
TOP = 31.0  # display cap for the released upper target (actual 36.3 C)


def read(arm):
    rows = list(csv.DictReader((SRC / f'{arm}.csv').open()))
    out = []
    for r in rows:
        s = int(r['step'])
        if s not in DAY:
            continue
        t = dt.datetime.fromtimestamp(int(r['epoch']), dt.timezone.utc)
        h = t.hour + t.minute / 60
        if not 6 <= h <= 20:
            continue
        out.append(dict(h=h, T=float(r['temperature']) - 273.15, csp=float(r['cooling_sp']) - 273.15,
                        top=min(float(r['target_high']) - 273.15, TOP), people=float(r['people']),
                        rel=int(r['released']), comfort=float(r['step_comfort'])))
    return sorted(out, key=lambda r: r['h'])


def main():
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED})
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 3.4), sharex=True)
    with (FIG / 'denver_timeline.csv').open('w', newline='') as h:
        w = csv.writer(h)
        w.writerow(['arm', 'hour', 'zone_temp_c', 'cooling_setpoint_c', 'controller_upper_target_c_capped',
                     'people_in_zone', 'released'])
        for ax, arm, title in zip(axes, ('unchanged', 'guarded'),
                                  ('Unchanged controller', 'With confirm-before-release (R2)')):
            d = read(arm)
            for r in d:
                w.writerow([arm, f"{r['h']:.3f}", f"{r['T']:.3f}", f"{r['csp']:.2f}", f"{r['top']:.2f}",
                            r['people'], r['rel']])
            hs = [r['h'] for r in d]
            step = 5 / 60
            for r in d:
                if r['people'] > 0:
                    ax.axvspan(r['h'], r['h'] + step, color=OCC, lw=0, zorder=0)
                if r['rel']:
                    ax.axvspan(r['h'], r['h'] + step, color=ORANGE, alpha=0.18, lw=0, zorder=0)
            ax.step(hs, [r['csp'] for r in d], where='post', color=MUTED, lw=1, ls='--', label='cooling setpoint')
            ax.step(hs, [r['top'] for r in d], where='post', color=ORANGE, lw=1.2, label='controller upper target')
            ax.plot(hs, [r['T'] for r in d], color=BLUE, lw=2, label='zone temperature')
            ax.set_ylim(20.5, TOP + 0.3)
            ax.set_xlim(6, 20)
            comfort = sum(r['comfort'] for r in d)
            ax.set_title(f'{title}: comfort loss that day {comfort:.2f}', fontsize=8, loc='left', color=INK)
            ax.set_ylabel('°C')
            ax.grid(color=GRID, lw=0.5, axis='y')
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
        axes[0].text(13.75, TOP - 0.4, 'zone released\n(target 36.3 °C, drawn at 31)', color=INK, fontsize=7, va='top')
        axes[1].legend(loc='upper left', frameon=False, fontsize=7, ncol=3)
        axes[1].set_xlabel('Hour of day 6 (light grey: one person present in VAV_30)')
        axes[1].set_xlim(6, 20)
    fig.tight_layout()
    fig.savefig(FIG / 'denver_timeline.pdf')
    fig.savefig(FIG / 'denver_timeline.png', dpi=200)


if __name__ == '__main__':
    main()

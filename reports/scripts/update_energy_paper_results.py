"""Regenerate descriptive evidence from completed, exposed energy campaign."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/round2/energy_campaign_20261205'
PAPER=ROOT/'reports/paper_round2_submission'

def main():
    receipt=OUT/'kaggle_v12_round2/remote_confirmation.json'
    d=json.loads(receipt.read_text());d.update(status='complete',public_score=.01823,verified_on='2026-12-05',source='Kaggle CLI competitions submissions; ref 59359543 COMPLETE')
    receipt.write_text(json.dumps(d,indent=2))
    fig,ax=plt.subplots(figsize=(7,2.35));bottom=[0.,0.]
    for c,label in [('boiler_gas','Boiler gas'),('fan','Fan'),('cooling','Cooling'),('pump','Pump'),('boiler_electric','Electric heat')]:
        vals=[]
        for b,w in [('building_train_1','atlanta_2'),('building_train_8','fairbanks_8')]:
            r=json.loads((OUT/'jobs'/f'screen__{b}__{w}__V12.json').read_text())
            buckets=list(r['by_occupancy_hour'].values())
            total=sum(z['energy']+z['carbon'] for z in buckets)
            vals.append(100*sum(z[c+'_weighted_energy']+z[c+'_weighted_carbon'] for z in buckets)/total)
        ax.barh(['Atlanta / train 1','Fairbanks / train 8'],vals,left=bottom,label=label)
        bottom=[a+b for a,b in zip(bottom,vals)]
    ax.set(xlabel='Share of weighted energy-cost + carbon loss (%)',xlim=(0,100))
    ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.3),fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'device_split.pdf');fig.savefig(OUT/'device_split.png',dpi=170);plt.close(fig)
    p=PAPER/'main.tex';s=p.read_text()
    s=s.replace('Candidate performance and independent new-building evaluation are\npending. This draft reports the priority analysis and experimental design;\nit does not yet establish a better controller or a Kaggle improvement.',
      'The primary candidate passes two-case screening but increases mean loss by 9.73\\% on all 30 training scenarios and by 1.52\\% on nine exposed regression scenarios. We reject it. Read-only metering identifies gas as the largest measured equipment contribution in both screening references. These results motivate a second, gas-informed intervention, without establishing a better controller.')
    s=s.replace("The same unchanged V12 policy is being rerun on Kaggle's current competition\ninput; the new score is pending.","Unchanged V12 scores 0.01823 on the current Kaggle input (submission 59359543, verified 5 December 2026). This is the Round Two public baseline; it is not comparable to the historical score after the leaderboard reset.")
    s=s.replace('Until the A/B campaign\nfinishes, this is a research objective, not an established result.','The completed A/B campaign rejects the first candidate; improved transferable control remains a research objective.')
    insert=r'''
\begin{figure}[ht]\centering
\includegraphics[width=.92\linewidth]{../../experiments/round2/energy_campaign_20261205/device_split.pdf}
\caption{Read-only V12 device accounting on the two screening references only. Gas contributes 60.79\% and 92.67\% of weighted energy-cost plus carbon loss. These are not physical-energy shares or all-training equipment attribution.}\label{fig:devices}
\end{figure}
\begin{table}[ht]\centering\small
\caption{Exposed two-case ablation: full-episode mean loss. The pump arm reproduces V12's scalar loss despite command changes; it has no measured energy effect in these cases.}
\begin{tabular}{lrr}\toprule
Arm & Mean loss & Change (\%)\\\midrule
V12 & .0232674 & 0.000\\
Outside-hours rest & .0228562 & -1.767\\
Pump & .0232674 & 0.000\\
Combined & .0228373 & -1.848\\\bottomrule
\end{tabular}\end{table}
\paragraph{Full evaluation rejects the screening gain.}
Training A30 increases from .0138547 to .0152028 (+9.73\%); comfort slightly improves, while energy cost and carbon increase. Regression B9 increases from .0197707 to .0200714 (+1.52\%), with worse comfort despite lower energy and carbon. Morning regressions occur on 305/628 and 146/186 windows, respectively. These are previously exposed datasets, without an independent confirmation claim. The primary fails its locked criteria and is not exported.
'''
    if '\\label{fig:devices}' not in s:s=s.replace('\\input{campaign_status.tex}',insert+'\n\\input{campaign_status.tex}')
    s=s.replace('The screening,\nA/B candidate results and an independent C evaluation must be reported\nbefore claiming a better supervisory controller.','The first candidate fails full A/B evaluation despite passing screening. A new candidate requires its own locked evaluation and an independent C cohort before any transfer claim.')
    s=s.replace('The pump arm changes zero commands and exactly reproduces V12; it is inactive, not evidence for a successful pump intervention.',"The pump arm reproduces V12's scalar loss despite command changes; it has no measured energy effect in these cases.")
    # Retain the old climate figure in the evidence directory; prioritize the new
    # device figure in the focused five-page draft.
    start=s.find('\\begin{figure}[ht]\\centering\n\\includegraphics[width=.92\\linewidth]{../../experiments/round2/energy_campaign_20261205/loss_by_climate.pdf}')
    if start>=0:
        end=s.index('\\end{figure}',start)+len('\\end{figure}')
        s=s[:start]+s[end:]
    start=s.find('\\section{What the reheat studies establish and do not establish}')
    end=s.index('\\section{Limitations and next decisions}')
    if start>=0:s=s[:start]+r'''\paragraph{Prior response evidence.}
The archived response studies retain both failed magnitude/arrival predictions and a separately locked structural result: 116 unique doses (20 active, 96 flat) classified correctly on three further buildings, with independent audit. This establishes neither temperature-response accuracy nor control improvement. We prioritize full-episode energy accounting rather than extrapolating that structural result to comfort.

'''+s[end:]
    gas=ROOT/'experiments/round2/gas_campaign_20261205/review.json'
    if gas.exists():
        s=s.replace('\\input{campaign_status.tex}',r'''\paragraph{Gas balance and the next locked screen.}
Two unchanged-V12 reruns match all 17,280 cached steps. Atlanta uses 8,465.60 kWh burner heat: 8,412.83 coil, 105.02 shell and -52.25 signed storage. Fairbanks uses 69,516.66 kWh: 69,308.82 coil, 241.83 shell and -33.99 storage. Gross tank charging and discharging are not additional gas. Shell shares are only 1.24\% and 0.35\%, so we prioritize coil demand. The next locked two-case screen combines bounded heating airflow reduction, warmer SAT during reheat, a small water-setpoint reset and causal adaptive prestart. Outcome is pending; no new notebook is qualified.''')
    p.write_text(s)
if __name__=='__main__':main()

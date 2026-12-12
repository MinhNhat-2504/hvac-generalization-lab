"""Milestone-only local paper update; source and numerical provenance retained."""
import shutil,subprocess,sys
from pathlib import Path
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205';PAPER=b.REPO/'reports/paper_round2_submission'
def main():
    history=PAPER/'history_before_state_machine_v2_20261205';history.mkdir(exist_ok=True)
    for name in ('main.tex','main.pdf'):
        if not (history/name).exists():shutil.copy2(PAPER/name,history/name)
    d=b.read(OUT/'v1_mode_accounting.json');s=(PAPER/'main.tex').read_text()
    a=s.index('\\paragraph{State-machine hypothesis');end=s.index('\\paragraph{Prior response evidence.}',a)
    paragraph=r'''\paragraph{State-machine hypothesis and versioned correction.}
V1 leaves the inherited core idle outside occupancy but uses manual saturated recovery. On the completed subset, matched-clock accounting shows that recovery can overwhelm off-hours savings. OFF also includes safety runs: it is not uniformly cheaper, especially in Fairbanks. These are descriptive comparisons, not a causal decomposition of fresh-air heat or an attainable savings bound.
'''
    paragraph+=r'\begin{center}\small\begin{tabular}{lrrr}\toprule Case & Total loss change & WEEKEND E+C & RECOVERY E+C\\\midrule'+'\n'
    wanted=('atlanta_2','denver_6','fairbanks_8','phoenix_5')
    for row in d['cases']:
        w=row['case']['weather']
        if w in wanted:
            modes=row['modes'];paragraph+=w.replace('_',r'\_')+f" & {row['loss_change_percent']:+.1f}\\% & {modes['WEEKEND']['change_percent']:+.1f}\\% & {modes['RECOVERY']['change_percent']:+.1f}\\%"+r'\\'+'\n'
    paragraph+=r'''\bottomrule\end{tabular}\end{center}
Percentages compare V12 at the same clock steps; recovery denominators can be small. All available cases and state/device ledgers are retained separately. V2 preserves OFF/WEEKEND trigger limits but replaces recovery and safety saturation with isolated V12 goal controllers. Heating uses warm SAT and floor pressure; lead is adjusted from observed arrival readiness. The same ten cases and unchanged occupied law are locked; results remain pending. Skipping unstarted ablations is a user-directed budget amendment, not evidence separating individual V2 changes.

Shutdown, burst recovery and supervisory scheduling already appear in Morev's public work~\cite{morev}. Our distinct question is the matched-simulator cost of controller-state boundaries and moderate recovery versus saturation; novelty and improved transfer require additional evidence. No repaired-simulator leaderboard gain is established.

'''
    if (OUT/'primary_review.json').exists():
        r=b.read(OUT/'primary_review.json');paragraph+=r'\paragraph{Completed V2 screen.} '+f"Mean loss change {r['loss_change_percent']:+.3f} percent; locked criteria "+('pass' if r['passed'] else 'fail')+f"; morning regressions {r['morning_failures']}/{r['morning_days']}. "+r'Exposed development only; no automatic submission.\par'+'\n'
        paragraph=paragraph.replace('results remain pending','completed results are reported below')
    s=s[:a]+paragraph+s[end:]
    if '\\bibitem{morev}' not in s:s=s.replace('\\end{thebibliography}',r'''\bibitem{morev} Semyon Morev. \emph{Stop Heating an Empty Building: Reward Anatomy and a Supervisory Layer for the NeurIPS 2026 Smart Buildings Challenge}. Public Round One code and manuscript. \url{https://github.com/MorS1337/sb26-stop-heating}.
\end{thebibliography}''')
    # Compress duplicated planning prose, preserving tables, source archives and gates.
    start=s.find('\\paragraph{Development and regression.}')
    stop=s.find('Both A and B require',start)
    if start>=0 and stop>start:s=s[:start]+r'\paragraph{Development and regression.} A contains 30 training scenarios; B contains nine previously exposed building/weather cases. Both run 8,640 steps; prefixes are not full results. Independent C remains required after selection.'+'\n\n'+s[stop:]
    (PAPER/'main.tex').write_text(s)
    subprocess.run([sys.executable,str(PAPER/'build.py')],cwd=b.REPO,check=True)
if __name__=='__main__':main()

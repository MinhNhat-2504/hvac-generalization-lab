"""Separate official-style draft; keeps active experiment paper and archives untouched."""
import hashlib,json,re,shutil,subprocess
from pathlib import Path
from pypdf import PdfReader
REPO=Path(__file__).resolve().parents[2];HERE=REPO/'reports/paper_round2_neurips_draft';OLD=REPO/'reports/paper_round2_submission'
INTRO=r'''
\section{Introduction}
Transferable building control must account for both the energy delivered now and the thermal state left for the next occupied period. The Smart Buildings Challenge evaluates one policy across previously unseen building and weather combinations~\cite{challengepaper}, using a simulator derived from the Smart Buildings Control Suite~\cite{controlsuite}. Reducing plant operation while nobody is present can therefore improve the immediate objective while increasing later recovery cost or discomfort. A short-window saving is not evidence of a full-episode improvement.

We study this interaction around an inherited PI/hold controller, V12~\cite{challenge,probe}. Two design choices are central: whether the occupied controller continues updating while its commands are overridden, and how a separate off-hours supervisor restores the building before occupancy. We compare an external rest override, an explicit state-machine prototype with saturated recovery, and a versioned correction using isolated goal controllers. The method uses public observations and metadata; privileged metering is restricted to offline diagnosis.

Our contribution is an evaluation and control-design study, not the invention of shutdown, PI, optimal start or online building identification. We separate completed evidence from proposed mechanisms: (i) full-horizon loss and device accounting, including rejected candidates; (ii) matched-clock measurements of state-dependent costs; and (iii) a locked ten-case screen of the revised recovery policy. The revised controller's performance remains pending. Neither a transfer improvement nor the cause of every observed regression is established by the current results.

\section{Related work}
\paragraph{Shutdown and recovery.}
Morev's \emph{Stop Heating an Empty Building} already studies empty-building shutdown, morning recovery and supervisory refinements, including load-driven hot-water reset~\cite{morev}. This directly motivates treating off-hours control as a distinct operating regime. Our narrower question concerns the cost of switching between inherited controller states and alternative recovery laws on one frozen patched simulator. We do not claim that four named modes or stopping an empty plant are new, and we have not established superiority to Morev's controller.

\paragraph{Physics-based allocation.}
The public \emph{Heat-Balance Dispatch} notebook by Kaggle user nmindui combines a zone thermal observer with joint AHU operating-point selection and per-zone airflow/reheat allocation~\cite{heatbalance}. Its source also includes thermal occupancy sensing. This provides a useful architectural contrast to the inherited PI core, especially for occupied-hour energy use. Its public code is a methodological reference here; we do not assert a verified current leaderboard score or reproduce its performance in this study.

\paragraph{Online identification.}
Shieh and Fu initialise per-zone grey-box models from layout information, update them online using recursive least squares, and map planned heat demand to plant commands~\cite{shieh}. Their study reports sensitivity to validation conditions and limited transfer to a second simulator. Our V2 recovery controller does not implement their model, planner or RLS learner: it adapts a bounded start lead from observed arrival readiness. This distinction prevents describing a small timing adaptation as full online system identification.

\section{Methods}
\subsection{State, observations and objective}
The policy receives the current public sensor vector, public time features and building metadata. It cannot use building/weather identifiers, future occupancy, hidden wall temperatures or reward telemetry as control inputs. Every episode starts from a clean controller state. We retain the benchmark's weighted comfort, energy-cost and carbon terms and average all 8,640 five-minute steps with equal scenario weights. The actual scorer, rather than a raw kWh surrogate, defines comparisons.

\subsection{Versioned supervisory state machine}
Let $[T_{\ell},T_u]$ denote the comfort interval. Observed positive headcount or active comfort mode selects OCCUPIED. Otherwise the next public scheduled window determines whether the controller enters RECOVERY, OFF or WEEKEND. Holidays cannot be predicted exactly from weekday/time features; recovery can consequently be unnecessary on an empty scheduled day.

OFF and WEEKEND request stopped equipment with minimum water setpoint. A handler starts a safety episode if any observed room exceeds the comfort interval by respectively 5 or 8 K. The release threshold is 2 K, with at least twelve actual running steps. These are experimental drift limits, not freezing, humidity or indoor-air-quality guarantees. A stopped pump or minimum setpoint does not certify zero physical boiler consumption; measured energy remains authoritative.

In V1, recovery and safety actions are manually saturated. V2 instead creates an isolated V12 goal core on entering RECOVERY, targeting the comfort interval. Each safety episode has its own goal core targeting $[T_{\ell}-2,T_u+2]$; that state is discarded when the episode ends. During heating, warm supply air and floor pressure are preferred. These recovery cores may update their own state while active, but the occupied core is never advanced during overridden off-hours operation. A fresh occupied V12 core is created on entry. The occupied control law itself is unchanged in this experiment.

\subsection{Causal lead adaptation}
The initial recovery lead is 36 steps. At the next observed transition to occupancy or comfort mode, a received temperature gap exceeding 0.2 K increases the next lead by six steps. If the building was observed ready at least twelve steps before that transition, the lead decreases by three steps. The lead is bounded to 12--60 steps. Updates use only already received observations; the one-step sensor age remains a limitation. This is a bounded readiness heuristic, not an optimality claim or a calibrated thermal forecast.

\subsection{Locked evaluation and follow-up designs}
The V2 screen contains the same ten exposed building/weather cases as V1. The first candidate must improve mean loss by at least 1\%, respect the fixed comfort bound, and avoid more than 2\% loss regression per case/building, with a $10^{-6}$ absolute tolerance. All morning regressions remain visible. Cancelling unstarted V1 ablations is recorded as a budget amendment; the combined V2 changes cannot isolate each mechanism causally.

Follow-up decisions require complete results. A homogeneous promising screen motivates full training evaluation; heterogeneous outcomes motivate a new public-history fallback experiment; uniformly non-improving climate means motivate a single-case recovery diagnosis. Other outcomes are inconclusive. The proposed fallback would observe safety activity in the first completed eligible empty night/weekend and only then decide whether to use a fresh outside-hours V12 core. It is not part of the evaluated V2 controller. The proposed occupied-hour factorial independently varies state reset and centre-versus-edge tracking. Neither follow-up has been run or validated.

A separately versioned V3 proposal removes the recovery pressure override, targets a lower-edge-plus-0.5-K PI centre on reheat-dominant entry, and requires three consecutive observations inside an inward-margin interval for 90\% of zones. The goal interval also changes the recovery AHU law, so this is a compound intervention. Capped lead is reduced only after two stalled, late arrivals; this does not identify a plant-capacity limit. A frozen development rule determines whether the causal fallback variant is evaluated, using complete V2 Fairbanks/Phoenix means. It does not route deployment by climate identifiers. V3 is queued after V2; no V3 performance is established.

'''
def main():
    HERE.mkdir(exist_ok=True);style=REPO/'reports/paper_submission/template/neurips_2026.sty';shutil.copy2(style,HERE/style.name)
    old=(OLD/'main.tex').read_text();abstract=old[old.index('\\begin{abstract}'):old.index('\\end{abstract}')+len('\\end{abstract}')]
    evidence=old[old.index('\\section{Existing evidence:'):old.index('\\begin{thebibliography}')]
    refs=old[old.index('\\begin{thebibliography}'):old.index('\\end{thebibliography}')]
    refs+='\\end{thebibliography}\n'
    preamble=r'''\documentclass{article}
\PassOptionsToPackage{numbers,compress}{natbib}
\usepackage[main,final]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{graphicx,booktabs,amsmath,hyperref,url}
\hypersetup{hidelinks}
\title{Where Does the Loss Go? Energy-First Supervisory HVAC Control Across Buildings}
\author{Nhat Trinh Ngoc Minh\\Faculty of Information Technology, Van Lang University\\\texttt{nhat.2474802010280@vanlanguni.vn}\\ORCID: 0009-0006-9477-9642}
\begin{document}\maketitle
\begin{center}\textbf{Working draft: V2 results pending; not submitted.}\\Uses the linked competition template; updated Round Two venue/rules remain unconfirmed.\end{center}
'''
    conclusion=r'''\section{Conclusion}
Completed experiments show why immediate off-hours energy reductions are insufficient: full-episode recovery and comfort can reverse their ranking. V2 tests isolated goal controllers and readiness-based lead adaptation under a locked development protocol. Its results and subsequent new-building confirmation remain outstanding; we therefore claim neither a qualified V13 nor a state-machine advantage across climates.
\label{maintextend}\clearpage
'''
    (HERE/'main.tex').write_text(preamble+abstract+INTRO+evidence+conclusion+refs+'\n\\end{document}\n')
    with (HERE/'build_console.log').open('w') as log:
        for _ in range(2):subprocess.run(['pdflatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(HERE/'main.log').read_text(errors='replace');assert not any(x in log for x in ('Overfull','undefined references','undefined citations'))
    aux=(HERE/'main.aux').read_text();mainpages=int(re.search(r'\\newlabel\{maintextend\}\{\{[^}]*\}\{(\d+)\}',aux).group(1));total=len(PdfReader(HERE/'main.pdf').pages)
    assert 4<=mainpages<=8,(mainpages,total)
    (HERE/'verification.json').write_text(json.dumps(dict(main_pages=mainpages,total_pages=total,style_sha256=hashlib.sha256(style.read_bytes()).hexdigest(),style_unmodified=True,pdf_sha256=hashlib.sha256((HERE/'main.pdf').read_bytes()).hexdigest(),v2_results='pending_not_inserted',v3_results='queued_not_measured',visual_review='pending',ready_to_submit=False,source_evidence_sha256=hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest()),indent=2));print(mainpages,total)
if __name__=='__main__':
    from build_round2_mode_results_paper import main as build_current_results
    build_current_results()

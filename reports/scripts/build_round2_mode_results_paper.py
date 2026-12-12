"""Build current mode-results paper; preserve previous evidence in labelled appendix."""
from pathlib import Path
import re,json,hashlib,shutil,subprocess,csv
from pypdf import PdfReader
REPO=Path(__file__).resolve().parents[2];PAPER=REPO/'reports/paper_round2_neurips_draft'
def main():
 current=(PAPER/'main.tex').read_text()
 if 'sec:carryover' in current or 'newbuilding_results' in current:
  raise RuntimeError('Superseded generator: current carry-over manuscript must be built directly with pdflatex; see reports/PAPER_CURRENT.json. No files overwritten.')
 signal=REPO/'experiments/round2/morning_abc_20261205/public_morning_signals/C/jobs/screen__building_train_8__phoenix_4__combined.public.csv'
 receipt=json.loads(signal.with_name(signal.name.replace('.public.csv','.signals.json')).read_text());assert hashlib.sha256(signal.read_bytes()).hexdigest()==receipt['public_trace_sha256']
 with signal.open() as f:recovery=[x for x in csv.DictReader(f) if x['mode']=='RECOVERY']
 assert len(recovery)==1032 and sum(x['dominant_demand']=='cooling' for x in recovery)==820
 old=(PAPER/'history_before_mode_results_20261205/main.tex').read_text();preamble=old[:old.index('\\begin{abstract}')].replace('Working draft: V2 results pending; not submitted.','Working draft: completed development results; not submitted.')
 abstract=r'''\begin{abstract}
Off-hours savings can be reversed by recovery and occupied operation. We study this trade-off in transferable HVAC control on a frozen, patched Smart Buildings simulator, using public observations and inherited PI/hold control. We compare six versioned supervisors on ten exposed building/weather cases and audit sixty full-episode traces. Carrying the recovery controller's state into occupied operation reduces morning regressions, whereas shallower off-hours drift alone does not. The predeclared combined policy C reduces mean total loss by 4.51\% but increases loss by 12.79\% on Phoenix\_4, failing the case-level gate. Matched-clock accounting finds 17.25 weighted-loss units saved in OFF/WEEKEND and 36.68 added in RECOVERY/OCCUPIED. Public temperature replay identifies cooling-dominant demand in 820 of 1,032 recovery steps on that case. This localizes an important tail failure without proving its physical cause. All cases are development data; new-building validation and a deployable repair remain outstanding.
\end{abstract}
'''
 body=(PAPER/'mode_results_main.tex').read_text();refs=old[old.index('\\begin{thebibliography}'):old.index('\\end{thebibliography}')+len('\\end{thebibliography}')]
 evidence=old[old.index('\\section{Existing evidence:'):old.index('\\section{Conclusion}')]
 appendix=r'''\clearpage\appendix
\section{Archived evidence from the preceding draft}
This appendix preserves earlier numerical tables, plots and development history from the preceding manuscript snapshot. References to pending V2 results or future experiments describe that earlier milestone; current completed results are in the main text. These historical paragraphs are not additional independent validation.
'''+evidence
 (PAPER/'main.tex').write_text(preamble+abstract+body+'\n\\label{maintextend}\\clearpage\n'+refs+appendix+'\n\\end{document}\n')
 with (PAPER/'build_console.log').open('w') as log:
  for _ in range(2):subprocess.run(['pdflatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
 log=(PAPER/'main.log').read_text(errors='replace');assert not any(x in log for x in ('Overfull','undefined references','undefined citations'))
 aux=(PAPER/'main.aux').read_text();pages=int(re.search(r'\\newlabel\{maintextend\}\{\{[^}]*\}\{(\d+)\}',aux).group(1));assert pages<=6,pages
 source=REPO/'reports/paper_submission/template/neurips_2026.sty';assert source.read_bytes()==(PAPER/source.name).read_bytes()
 info=dict(status='completed_development_results',main_pages=pages,total_pages=len(PdfReader(PAPER/'main.pdf').pages),style_unmodified=True,pdf_sha256=hashlib.sha256((PAPER/'main.pdf').read_bytes()).hexdigest(),mode_data_sha256=hashlib.sha256((REPO/'experiments/round2/morning_abc_20261205/paper_mode_figure/data.json').read_bytes()).hexdigest(),historical_evidence='Preserved original PDF/TeX in history_before_mode_results_20261205 and numerical evidence appendix',visual_review='pending',ready_to_submit=False)
 (PAPER/'verification.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
 alias=REPO/'reports/paper_round2_submission';shutil.copy2(PAPER/'main.pdf',alias/'main.pdf')
 (alias/'build_verification.json').write_text(json.dumps(dict(status='compatibility_alias',canonical_source='reports/paper_round2_neurips_draft/main.tex',canonical_pdf='reports/paper_round2_neurips_draft/main.pdf',pdf_sha256=info['pdf_sha256'],ready_to_submit=False),indent=2))
if __name__=='__main__':main()

"""Builds an anonymous copy of the Round Two paper: main_anon.tex/.pdf next to main.tex.
Only the style option changes ([main,final] -> [main], so the template prints 'Anonymous Author(s)'),
and the draft banner is dropped. main.tex is never modified. The PDF text is then scanned for identifying
strings; the build fails if any remain."""
import re, subprocess, sys
from pathlib import Path

P = Path(__file__).resolve().parents[2] / 'reports/paper_round2_neurips_draft'
IDENT = ['Minh', 'Nhat', 'Trinh', 'Van Lang', 'vanlanguni', 'ORCID', '0009-0006', 'mnhat', 'MNhat2504', '2474802010280']
s = (P / 'main.tex').read_text(encoding='utf-8')
assert s.count(r'\usepackage[main,final]{neurips_2026}') == 1
s = s.replace(r'\usepackage[main,final]{neurips_2026}', r'\usepackage[main]{neurips_2026}')
s = re.sub(r'\\begin\{center\}\\textbf\{Draft, not submitted\.\}.*?\\end\{center\}\n', '', s, count=1, flags=re.S)
(P / 'main_anon.tex').write_text(s, encoding='utf-8', newline='\n')
for _ in range(2):
    r = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', 'main_anon.tex'],
                       cwd=P, capture_output=True, text=True, errors='replace')
    if r.returncode: sys.exit('pdflatex failed; see main_anon.log')
txt = subprocess.run(['pdftotext', 'main_anon.pdf', '-'], cwd=P, capture_output=True, text=True, errors='replace').stdout
found = [w for w in IDENT if w.lower() in txt.lower()]
log = (P / 'main_anon.log').read_text(errors='replace')
pages = re.search(r'Output written on main_anon\.pdf \((\d+) pages', log).group(1)
print('pages', pages, 'overfull', log.count('Overfull'), 'undefined', log.count('undefined'),
      'anonymous_author', 'Anonymous Author' in txt, 'identifying_strings', found)
sys.exit(1 if found else 0)

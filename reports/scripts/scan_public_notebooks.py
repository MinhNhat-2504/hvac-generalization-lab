"""Static safety and structure scan of downloaded public notebooks (no code from them is executed).

For each notebooks/<slug>/<slug>.ipynb: extracts code cells to <slug>.code.py, lists imports, risky calls,
long encoded strings, dataset/model dependencies from kernel-metadata.json, Policy subclasses and the
server-run call. Writes public_benchmark_20261206/scan.json."""
import ast, json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2] / 'experiments/round2/public_benchmark_20261206'
RISKY = [r'\bsubprocess\b', r'\bos\.system\b', r'\bos\.popen\b', r'\bsocket\b', r'\brequests\b', r'\burllib\b', r'\bhttp\.client\b',
         r'\beval\(', r'\bexec\(', r'\bcompile\(', r'\b__import__\(', r'\bbase64\b', r'\bpickle\b', r'\bmarshal\b', r'\bzlib\b',
         r'\bpip install\b', r'^\s*!', r'\bshutil\.rmtree\b', r'\bos\.remove\b', r'\bctypes\b', r'\bimportlib\b', r'/kaggle/working']
out = {}
for nbp in sorted(ROOT.glob('notebooks/*/*.ipynb')):
    slug = nbp.parent.name
    nb = json.loads(nbp.read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    code = '\n\n# ---- cell ----\n'.join(cells)
    (nbp.parent / f'{slug}.code.py').write_text(code, encoding='utf-8')
    meta = json.loads((nbp.parent / 'kernel-metadata.json').read_text(encoding='utf-8'))
    imports = set()
    try:
        tree = ast.parse('\n'.join(l for l in code.splitlines() if not l.lstrip().startswith(('!', '%'))))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import): imports |= {a.name.split('.')[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module: imports.add(n.module.split('.')[0])
        classes = [(n.name, [ast.unparse(b) for b in n.bases]) for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        parse_ok = True
    except SyntaxError as e:
        classes, parse_ok = [], f'SyntaxError {e}'
    risky = {}
    for pat in RISKY:
        hits = [i + 1 for i, l in enumerate(code.splitlines()) if re.search(pat, l)]
        if hits: risky[pat] = hits[:8]
    longstr = [len(m.group(0)) for m in re.finditer(r'[A-Za-z0-9+/=]{400,}', code)]
    runcall = [l.strip()[:160] for l in code.splitlines() if 'InferenceServer(' in l]
    out[slug] = dict(code_cells=len(cells), code_chars=len(code), parse_ok=parse_ok, imports=sorted(imports),
                     risky=risky, long_encoded_strings=longstr[:5], n_long_encoded=len(longstr),
                     classes=classes[:40], server_call=runcall,
                     dataset_sources=meta.get('dataset_sources'), kernel_sources=meta.get('kernel_sources'),
                     model_sources=meta.get('model_sources'), enable_internet=meta.get('enable_internet'),
                     enable_gpu=meta.get('enable_gpu'))
(ROOT / 'scan.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
for k, v in out.items():
    print('=' * 8, k)
    for f in ('code_cells', 'code_chars', 'parse_ok', 'imports', 'n_long_encoded', 'server_call', 'dataset_sources', 'kernel_sources', 'model_sources', 'enable_internet', 'enable_gpu'):
        print(f'  {f}: {v[f]}')
    print('  risky:', v['risky'])
    print('  classes:', [c for c in v['classes']][:12])

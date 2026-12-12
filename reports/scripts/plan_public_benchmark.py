"""Writes public_benchmark_20261206/plan.json: arms (V12 + public notebooks) and cases (10 gate cases first).
Records notebook provenance (Kaggle ref, kernel metadata, sha256) and the static-scan result for each notebook."""
import json, time
from pathlib import Path
import energy_campaign_worker as b

OUT = b.REPO / 'experiments/round2/public_benchmark_20261206'
NB = {
    'cold_initial_prepared': 'penguin069/smart-buildings-cold-initial-prepared-nov15',
    'hot_loop_full': 'penguin069/smart-buildings-hot-loop-full-nov14',
    'sb_v3bugsaw': 'plarmuseau/sb-v3bugsaw',
}
scan = json.loads((OUT / 'scan.json').read_text(encoding='utf-8'))
models = {'V12': dict(kind='v12', path=(b.ROOT / 'policies/V12.py').relative_to(b.REPO).as_posix(), sha256=b.sha(b.ROOT / 'policies/V12.py'))}
for arm, ref in NB.items():
    slug = ref.split('/')[1]; p = OUT / 'notebooks' / slug / f'{slug}.ipynb'
    s = scan[slug]
    assert not s['risky'] and not s['n_long_encoded'] and not s['dataset_sources'] and not s['model_sources'], slug
    models[arm] = dict(kind='notebook', kaggle_ref=ref, path=p.relative_to(b.REPO).as_posix(), sha256=b.sha(p),
                       kernel_metadata=json.loads((p.parent / 'kernel-metadata.json').read_text(encoding='utf-8')),
                       scan=dict(imports=s['imports'], risky=s['risky'], code_chars=s['code_chars']))
gate = json.loads((b.REPO / 'experiments/round2/v13cand_h3_20261206/plan.json').read_text())['gate_cases']
plan = dict(status='K1 public benchmark, screen on 10 gate cases', created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            purpose='Measure public notebook policies against V12 on the frozen local simulator; no tuning, no upload, no submission.',
            isolation='workers run under unshare -rn (no network); notebooks pass static scan; Kaggle setup cell skipped; stub inference server',
            models=models, cases=gate)
b.write(OUT / 'plan.json', plan)
print(json.dumps({k: (v['kind'], v['sha256'][:12]) for k, v in models.items()}, indent=1), len(gate), 'cases')

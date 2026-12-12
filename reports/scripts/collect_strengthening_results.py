"""Collect a complete private strengthening study with a hashed file manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    root=repo/'experiments/runs/paper_strengthening_20261108'
    status=json.loads((root/'status.json').read_text())
    review=json.loads((root/'verified_review.json').read_text())
    if status.get('status')!='complete_verified' or status['completed']!=20 or review.get('status')!='strengthening_complete_verified':raise ValueError('study incomplete')
    plan=repo/'reports/paper_submission/generated/strengthening/plan.json'
    if sha(plan.read_bytes())!=review['selection_plan_sha256']:raise ValueError('plan changed')
    files={p.relative_to(repo).as_posix():p.read_bytes() for p in root.rglob('*.json')}
    files[plan.relative_to(repo).as_posix()]=plan.read_bytes()
    if a.output.exists():raise FileExistsError('preserve existing archive: '+str(a.output))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    manifest=dict(scope='private_posthoc_memory_and_development_baseline',files_sha256={n:sha(b) for n,b in files.items()},
                  selection_plan_sha256=sha(plan.read_bytes()),notebook_exported=False)
    with zipfile.ZipFile(a.output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):z.writestr(name,data)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(a.output) as z:
        for name,h in manifest['files_sha256'].items():
            if sha(z.read(name))!=h:raise ValueError('archive verification failed')
    print('STRENGTHENING_RESULTS_BUNDLE_VERIFIED',len(files),'files; SHA256',sha(a.output.read_bytes()),str(a.output))

if __name__=='__main__':main()

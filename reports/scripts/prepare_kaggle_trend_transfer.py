"""Private additive Fitlab transfer for the independent Kaggle-only queue."""
import hashlib,json,zipfile
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

INSTALLER='''import argparse,hashlib,json
from pathlib import Path,PurePosixPath
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);a=p.parse_args()
repo=a.repo.resolve();src=Path(__file__).resolve().parent
m=json.loads((src/'manifest.json').read_text());pending=[]
for n,h in m['preserved_frozen_sha256'].items():
 if sha(repo/n)!=h:raise ValueError('original frozen source changed: '+n)
for n,h in m['files_sha256'].items():
 q=PurePosixPath(n);dst=(repo/n).resolve();origin=src/'payload'/n
 if q.is_absolute() or '..' in q.parts or ':' in n or chr(92) in n or not dst.is_relative_to(repo):raise ValueError('unsafe path')
 if sha(origin)!=h:raise ValueError('payload hash differs: '+n)
 if dst.exists():
  if sha(dst)!=h:raise ValueError('existing file differs; no files installed: '+n)
 else:
  if not n.startswith(('reports/scripts/','reports/paper_submission/generated/','smart_buildings/training_scenarios/','smart_buildings/holdout_scenarios/dev/','experiments/runs/damper_refinement/')):raise ValueError('unexpected new target scope')
  if n in m['preserved_frozen_sha256']:raise ValueError('cannot add/replace frozen file')
  pending.append((origin,dst))
for origin,dst in pending:
 dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(origin.read_bytes())
for n,h in m['preserved_frozen_sha256'].items():
 if sha(repo/n)!=h:raise ValueError('frozen source changed')
for n,h in m['files_sha256'].items():
 if sha(repo/n)!=h:raise ValueError('installed hash mismatch')
print('KAGGLE_TRANSFER_VERIFIED',len(m['files_sha256']),'files;',len(pending),'new;347frozen files unchanged')
'''

def main():
    p=json.loads((REPO/'experiments/runs/kaggle_trend_20261110/protocol.json').read_text())
    for n,h in {**p['source_sha256'],**p['preserved_frozen_sha256'],**p['input_sha256']}.items():
        if sha(REPO/n)!=h:raise ValueError('locked input differs '+n)
    names=set(p['source_sha256'])|set(p['input_sha256'])|{p['baseline_path'],'reports/scripts/test_kaggle_trend.py','reports/scripts/run_paper_lastmile.py','reports/scripts/run_paper_robustness.py','reports/paper_submission/generated/full_factorial/plan.json'}
    target=REPO/'experiments/deployment/hvac-kaggle-trend.zip';target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('preserve existing transfer ZIP')
    manifest=dict(status='private_kaggle_transfer_not_launched',files_sha256={n:sha(REPO/n) for n in sorted(names)},preserved_frozen_sha256=p['preserved_frozen_sha256'],scientific_protocol_preview_sha256=sha(REPO/'experiments/runs/kaggle_trend_20261110/protocol.json'),max_workers=1,paper_worker_change=False)
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for n in sorted(names):z.write(REPO/n,'payload/'+n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n');z.writestr('install_kaggle.py',INSTALLER)
        z.write(REPO/'reports/KAGGLE_TREND_20261110.md','EXECUTION.md')
    with zipfile.ZipFile(target) as z:
        for n,h in manifest['files_sha256'].items():
            if hashlib.sha256(z.read('payload/'+n)).hexdigest()!=h:raise ValueError('ZIP payload differs')
    report=dict(status='private_transfer_verified',zip_path=str(target.relative_to(REPO)),zip_bytes=target.stat().st_size,zip_sha256=sha(target),payload_files=len(names),remote_launched=False,local_queue='stopped at user request to use Fitlab')
    (REPO/'experiments/runs/kaggle_trend_20261110/transfer_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

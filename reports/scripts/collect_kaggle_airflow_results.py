"""Export a terminal Kaggle airflow/SAT run for private local audit; no restart."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def collect(repo,output):
    repo=repo.resolve();root=repo/'experiments/runs/kaggle_airflow_20261113'
    status=json.loads((root/'status.json').read_text())
    print(json.dumps(status,indent=2))
    if status.get('status') not in ('complete_no_candidate','complete_notebook_ready'):
        raise RuntimeError('Run is not terminal; inspect scheduler.log rather than restarting blindly')
    if status.get('worker') or status.get('active'):raise ValueError('Worker still recorded')
    protocol=json.loads((root/'protocol.json').read_text())
    for n,h in {**protocol['source_sha256'],**protocol['preserved_frozen_sha256'],**protocol['input_sha256']}.items():
        if digest(repo/n)!=h:raise ValueError('Frozen dependency differs '+n)
    if digest(repo/protocol['baseline_path'])!=protocol['baseline_sha256']:
        raise ValueError('Reference baseline differs')
    files=[p for p in root.rglob('*.json') if p.is_file()]
    files += [repo/n for n in protocol['source_sha256']]+[repo/protocol['baseline_path']]
    if status['status']=='complete_notebook_ready':
        review=json.loads((root/'final_review.json').read_text())
        folder=repo/'experiments/submission'/('kaggle_'+review['arm'])
        for n,k in (('submission.ipynb','notebook_sha256'),('submission_policy.py','source_sha256')):
            if digest(folder/n)!=review[k]:raise ValueError('Exported notebook/source differs')
        files += [folder/n for n in ('submission.ipynb','submission_policy.py','manifest.json')]
    manifest=dict(status='private_kaggle_airflow_return',run_status=status['status'],
                  protocol_sha256=digest(root/'protocol.json'),
                  files_sha256={p.relative_to(repo).as_posix():digest(p) for p in sorted(set(files))},
                  scope='Kaggle engineering screen/training/dev only; no organizer-score claim or submission.')
    if output.exists():
        with zipfile.ZipFile(output) as z:
            if json.loads(z.read('manifest.json'))!=manifest:raise ValueError('Preserve different existing bundle')
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
            for n in manifest['files_sha256']:z.write(repo/n,n)
            z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(output) as z:
        for n,h in manifest['files_sha256'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('Bundle payload differs '+n)
    print('KAGGLE_AIRFLOW_RETURN_VERIFIED',output,digest(output),len(manifest['files_sha256']),'files')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();collect(a.repo,a.output.resolve())

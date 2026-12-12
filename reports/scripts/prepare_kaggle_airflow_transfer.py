"""Additive private transfer for airflow qualification; no paper modification."""
import hashlib
import json
from pathlib import Path
import zipfile
from prepare_kaggle_trend_transfer import INSTALLER
REPO=Path(__file__).resolve().parents[2]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=json.loads((REPO/'experiments/runs/kaggle_airflow_20261113/protocol.json').read_text())
    extra=json.loads((REPO/'reports/paper_submission/incoming/dynamic_20261110_280d274c6144/experiments/runs/paper_dynamic_study_20261109/protocol.json').read_text())['source_sha256']
    frozen={**p['preserved_frozen_sha256'],**extra}
    for n,h in {**frozen,**p['source_sha256'],**p['input_sha256']}.items():
        if sha(REPO/n)!=h:raise ValueError('locked source/input differs '+n)
    names=set(p['source_sha256'])|set(p['input_sha256'])|{p['baseline_path'],'reports/scripts/run_paper_lastmile.py','reports/scripts/run_paper_robustness.py','reports/paper_submission/generated/full_factorial/plan.json','tests/test_cooling_lift.py','tests/test_online_actuator.py','tests/test_heat_delivery.py'}
    manifest=dict(status='private_airflow_transfer_not_launched',files_sha256={n:sha(REPO/n) for n in sorted(names)},preserved_frozen_sha256=frozen,scientific_protocol_preview_sha256=sha(REPO/'experiments/runs/kaggle_airflow_20261113/protocol.json'),max_workers=4,paper_worker_change=False)
    target=REPO/'experiments/deployment/hvac-kaggle-airflow.zip'
    if target.exists():raise FileExistsError('preserve existing package')
    installer=INSTALLER.replace("'reports/scripts/','reports/paper_submission/generated/'","'reports/scripts/','tests/','reports/paper_submission/generated/'").replace('347frozen files unchanged','frozen files unchanged')
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for n in sorted(names):z.write(REPO/n,'payload/'+n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        z.writestr('install_kaggle.py',installer)
        z.write(REPO/'reports/KAGGLE_AIRFLOW_20261113.md','EXECUTION.md')
    with zipfile.ZipFile(target) as z:
        for n,h in manifest['files_sha256'].items():
            if hashlib.sha256(z.read('payload/'+n)).hexdigest()!=h:raise ValueError('ZIP payload differs')
    report=dict(status='private_airflow_package_verified_not_launched_on_fitlab',path=str(target.relative_to(REPO)),zip_sha256=sha(target),zip_bytes=target.stat().st_size,payload_files=len(names),frozen_files=len(frozen),max_workers=4)
    (REPO/'experiments/runs/kaggle_airflow_20261113/transfer_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

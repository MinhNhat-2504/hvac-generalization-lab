"""Wait for explicitly authorized V12 notebookversion13 then submit once."""
from pathlib import Path
import json,subprocess,time,shutil
REPO=Path(__file__).resolve().parents[2];OUT=REPO/'experiments/round2/energy_campaign_20261205/kaggle_v12_round2'
CLI=shutil.which('kaggle');KERNEL='mnhat2504/notebook6e3489fb0b'
def write(v):
    p=OUT/'submission_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(v,updated_at=time.time()),indent=2));t.replace(p)
def main():
    if (OUT/'submit_receipt.json').exists():return
    previous=OUT/'submission_status.json'
    if previous.exists() and json.loads(previous.read_text()).get('status')=='submitting':
        # Interrupted after submit request: inspect remote submissions first,
        # never consume another daily slot by blind retry.
        print('Previous submission in flight; remote confirmation required before retry.',flush=True);return
    for _ in range(720):
        p=subprocess.run([CLI,'kernels','status',KERNEL],capture_output=True,text=True);text=p.stdout+p.stderr
        if p.returncode:write(dict(status='status_retry',detail=text[-1500:]));time.sleep(60);continue
        if 'complete' in text.lower():
            # Pin exactversion;neverlatest/newcontroller. Omitted quietmetadata.
            command=[CLI,'competitions','submit','neurips-2026-smart-buildings','-k',KERNEL,'-v','13','-f','submission.parquet','-m','Round 2 baseline: unchanged V12/projected_reserve20, rerun on current competition input. Previous 0.01677 belongs to Round 1; no new controller claim.']
            write(dict(status='submitting',kernel=KERNEL,version=13));q=subprocess.run(command,capture_output=True,text=True)
            receipt=dict(returncode=q.returncode,output=q.stdout+q.stderr,kernel=KERNEL,version=13,updated_at=time.time());(OUT/'submit_receipt.json').write_text(json.dumps(receipt,indent=2));write(dict(status='submitted' if q.returncode==0 else 'submission_failed',**receipt));return
        if 'error' in text.lower() or 'cancel' in text.lower():write(dict(status='notebook_failed',detail=text));return
        write(dict(status='notebook_running',kernel=KERNEL,version=13,detail=text[-1000:]));time.sleep(60)
    write(dict(status='timeout_no_submission'))
if __name__=='__main__':main()

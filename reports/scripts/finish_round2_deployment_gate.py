"""Windows background supervisor and postprocessing for the locked WSL study.

Never regenerates/refits, changes source hashes, deletes data, or changes gates.
Completed cases are reused only through the frozen runner's verification.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'experiments/round2/analysis/deployment_gate_20261204'
WSL_REPO='/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab'
PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python'

def read(p):return json.loads(p.read_text())
def state(**data):
    p=OUT/'pipeline.json';temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(updated_at=time.time(),**data),indent=2));temp.replace(p)

def main():
    import msvcrt
    handle=(OUT/'pipeline.lock').open('a+b')
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('A deployment pipeline supervisor is already active')
    restarts=0;child=None
    while True:
        if (OUT/'error.json').exists():raise RuntimeError('Frozen runner reported an error; inspect error.json, no automatic mutation/retry')
        s=read(OUT/'status.json') if (OUT/'status.json').exists() else {}
        state(status='waiting_for_collection',completed=s.get('completed',0),total=9,restarts=restarts)
        if s.get('status')=='complete_verified' and s.get('completed')==s.get('total')==9:break
        command=['wsl','-d','Ubuntu','--','ps','-eo','args=']
        proc=subprocess.run(command,capture_output=True,text=True)
        if proc.returncode:raise RuntimeError('Cannot inspect WSL; preserve study and report failure')
        active=[line for line in proc.stdout.splitlines() if 'python' in line and 'run_round2_deployment_gate.py' in line]
        if not active:
            if child is not None and child.poll() not in (None,0):raise RuntimeError('Resumed coordinator failed; inspect resume.log')
            if restarts>=3:raise RuntimeError('Three coordinator restarts reached; preserve all data')
            log=(OUT/'resume.log').open('a')
            child=subprocess.Popen(['wsl','-d','Ubuntu','--cd',WSL_REPO,'--',PY,'-u','reports/scripts/run_round2_deployment_gate.py','run'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            log.close();restarts+=1
        time.sleep(30)
    for stage,script in [('independent_audit','audit_round2_deployment_gate.py'),('summary','summarize_round2_deployment_gate.py')]:
        state(status=stage,completed=9,total=9)
        with (OUT/(stage+'.log')).open('w') as log:
            subprocess.run([sys.executable,str(REPO/'reports/scripts'/script)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
    state(status='paper_build',completed=9,total=9)
    with (OUT/'paper_build_final.log').open('w') as log:
        subprocess.run([sys.executable,str(REPO/'reports/paper_round2/build.py')],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Rendering cannot replace visual inspection; leave the QA marker pending.
    review=read(OUT/'verified_review.json')
    with (REPO/'PROJECT_CONTEXT.md').open('a',encoding='utf-8') as f:
        f.write('\n### 2026-12-04: Deployment ensemble collection/automatic audit COMPLETE\n'+
            '- All9new-building cases completed; independent ensemble/public-label/metric audit and report generation pass. Primary qualification='+str(review['passed'])+'. Summary='+json.dumps(review['summary'])+'\n'+
            '- Equal-building errors='+json.dumps(review['metrics']['overall']['mae'])+'; primaryconfusion='+json.dumps(review['confusions']['primary'])+'; gates='+json.dumps(review['gates'])+'\n'+
            '- LocalR2paper rebuilt with results; PDF/standalone plot visual inspection remains pending. Read analysis/deployment_gate_20261204/verified_review.json, independent_audit.json and pipeline.json. No controller/notebook/export/push/OpenReview change. NEXT inspect finalPDF/plots and interpret all failed gates without refitting on this cohort.\n')
    state(status='complete_audited_paper_built_visual_review_pending',completed=9,total=9,primary_passed=review['passed'],summary=review['summary'])
    print('DEPLOYMENT_PIPELINE_COMPLETE',review['passed'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        state(status='failed',error=repr(error));raise

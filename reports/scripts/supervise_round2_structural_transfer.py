"""Durable Windows supervisor: one WSL case, memory admission, no duplicate run."""
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil

REPO=Path(__file__).resolve().parents[2];OUT=REPO/'experiments/round2/analysis/structural_transfer_20261204'
WSL_REPO='/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab';PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python';SCRIPT='reports/scripts/run_round2_structural_transfer.py'

def read(path):return json.loads(path.read_text())
def status(**d):
    path=OUT/'pipeline.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(dict(updated_at=time.time(),**d),indent=2));temp.replace(path)
def wslargs(command):return ['wsl','-d','Ubuntu','--cd',WSL_REPO,'--',PY,'-u',SCRIPT,*command]
def existing():
    p=subprocess.run(['wsl','-d','Ubuntu','--','ps','-eo','pid=,args='],capture_output=True,text=True)
    if p.returncode:raise RuntimeError('CannotinspectWSL;stopwithoutlaunchingduplicate')
    return [line for line in p.stdout.splitlines() if 'python' in line and 'run_round2_structural_transfer.py' in line]
def check_error():
    if (OUT/'error.json').exists():raise RuntimeError('Frozenrunnererror:inspecterror.json;noautomaticdata/source/parameterchange')
def wait_memory(completed):
    while psutil.virtual_memory().available/2**30<1.25:
        check_error();status(status='waiting_for_ram',completed=completed,total=9,available_gib=psutil.virtual_memory().available/2**30,minimum_start_gib=1.25);time.sleep(30)
def run(command,log):
    with log.open('a') as f:
        child=subprocess.Popen(wslargs(command),cwd=REPO,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        while child.poll() is None:
            check_error();status(status='running',stage=command[0],index=None if '--index' not in command else int(command[-1]),completed=sum(1 for p in OUT.glob('*.reference.json') if p.with_name(p.name.replace('.reference.json','.json')).exists()),total=9,relay_pid=child.pid,available_gib=psutil.virtual_memory().available/2**30);time.sleep(20)
        if child.returncode:raise RuntimeError('WSLstagefailed:'+str(command)+';inspect'+str(log))

def main():
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True);handle=(OUT/'pipeline.lock').open('a+b')
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('Astructuraltransfersupervisorisalreadyactive')
    check_error();status(status='starting',completed=0,total=9)
    while existing():status(status='adopting_existing_worker',completed=0,total=9);time.sleep(20);check_error()
    if not (OUT/'cohort.json').exists():
        if (OUT/'generation_started.json').exists():raise RuntimeError('Partialgenerationpreserved;inspectbeforeanyresume')
        wait_memory(0);run(['generate'],OUT/'generation.log')
    cohort=read(OUT/'cohort.json')
    for i,item in enumerate(cohort['cases']):
        check_error();key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
        if path.exists():continue
        while existing():status(status='adopting_existing_worker',completed=i,total=9);time.sleep(20);check_error()
        wait_memory(i);run(['case','--index',str(i)],OUT/'coordinator.log')
    for stage,script in [('review','review_round2_structural_transfer.py'),('independent_audit','audit_round2_structural_transfer.py'),('report','report_round2_structural_transfer.py')]:
        status(status=stage,completed=9,total=9)
        with (OUT/(stage+'.log')).open('w') as f:subprocess.run([sys.executable,str(REPO/'reports/scripts'/script)],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True)
    status(status='paper_build',completed=9,total=9)
    with (OUT/'paper_build_final.log').open('w') as f:subprocess.run([sys.executable,str(REPO/'reports/paper_round2/build.py')],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=read(OUT/'verified_review.json')
    with (REPO/'PROJECT_CONTEXT.md').open('a',encoding='utf-8') as f:f.write('\n### 2026-12-04: Fresh structural confirmation automatic processing COMPLETE\n- All9cases collected, strictbranch/publicpredictionreceipt review andindependent audit/report pass. Structuralpassed='+str(r['passed'])+'; summary='+json.dumps(r.get('summary',{}))+'\n- LocalR2paper rebuilt withverifiedresults; visualQA PENDING. Noamplitudefit/controller/notebook/V13. Seeanalysis/structural_transfer_20261204. NEXT inspectPDF andallgroups/absence before interpretingstructuralqualification.\n')
    status(status='complete_audited_paper_built_visual_review_pending',completed=9,total=9,passed=r['passed'],summary=r.get('summary',{}));print('STRUCTURAL_PIPELINE_COMPLETE',r['passed'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:status(status='failed',error=repr(error));raise

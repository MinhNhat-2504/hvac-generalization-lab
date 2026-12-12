"""Single-worker durable Windows/WSL supervisor with RAM admission."""
import json,subprocess,sys,time
import psutil
from run_round2_headroom import OUT,REPO,read,write,verify
WSL_REPO='/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab'
PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python'
SCRIPT='reports/scripts/run_round2_headroom.py'
def status(**v):write(OUT/'pipeline.json',dict(updated_at=time.time(),**v))
def existing():
    p=subprocess.run(['wsl','-d','Ubuntu','--','ps','-eo','pid=,args='],text=True,capture_output=True)
    if p.returncode:raise RuntimeError('CannotinspectWSL;noduplicateworker')
    return [s for s in p.stdout.splitlines() if 'python' in s and any(n in s for n in ('run_round2_headroom.py','run_round2_structural_transfer'))]
def check():
    if (OUT/'error.json').exists():raise RuntimeError('Inspectpreservederror.json;noautomaticmodel/datachanges')
def run(args,log):
    with log.open('a') as f:
        p=subprocess.Popen(['wsl','-d','Ubuntu','--cd',WSL_REPO,'--',PY,'-u',SCRIPT,*args],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        while p.poll() is None:check();status(status='running',stage=args[0],index=int(args[-1]) if '--index' in args else None,completed=completed(),total=9,relay_pid=p.pid,available_gib=psutil.virtual_memory().available/2**30);time.sleep(20)
        if p.returncode:raise RuntimeError('WSLstagefailed:'+str(args)+';inspect'+str(log))
def completed():
    if not (OUT/'cohort.json').exists():return 0
    return sum((OUT/(v['building']+'__'+v['weather']+'.json')).exists() for v in read(OUT/'cohort.json')['cases'])
def admit():
    while True:
        check();active=existing();ram=psutil.virtual_memory().available/2**30
        if not active and ram>=1.25:return
        status(status='adopting_existing_worker' if active else 'waiting_for_ram',completed=completed(),total=9,available_gib=ram,minimum_start_gib=1.25);time.sleep(30)
def main():
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True);handle=(OUT/'pipeline.lock').open('a+b')
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    verify(False);check()
    if not (OUT/'cohort.json').exists():admit();run(['generate'],OUT/'generation.log')
    assert (OUT/'initial_cohort_audit.json').exists()
    for i,item in enumerate(read(OUT/'cohort.json')['cases']):
        if (OUT/(item['building']+'__'+item['weather']+'.json')).exists():continue
        admit();run(['case','--index',str(i)],OUT/'coordinator.log')
    for stage,script in [('review','review_round2_headroom.py'),('independent_audit','audit_round2_headroom.py'),('report','report_round2_headroom.py')]:
        status(status=stage,completed=9,total=9)
        with (OUT/(stage+'.log')).open('a') as f:subprocess.run([sys.executable,str(REPO/'reports/scripts'/script)],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (OUT/'paper_build.log').open('a') as f:subprocess.run([sys.executable,str(REPO/'reports/paper_round2/build.py')],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=read(OUT/'verified_review.json');status(status='complete_audited_paper_built_visual_review_pending',completed=9,total=9,passed=r['passed'])
    with (REPO/'PROJECT_CONTEXT.md').open('a',encoding='utf-8') as f:f.write('\n### 2026-12-05: Publicheadroom fresh pipeline complete\n- All9cases strictreview/independentaudit/report/localpaperbuild complete. Passed='+str(r['passed'])+';seeanalysis/headroom_transfer_20261205. PDFvisualQA PENDING;noamplitudemodel/controller/notebook/V13.\n')
if __name__=='__main__':
    try:main()
    except Exception as error:status(status='failed',error=repr(error));raise

"""Bounded2worker full-episode campaign; durable resume and lightweight review."""
import subprocess,sys,time
from pathlib import Path
import psutil
from energy_campaign_worker import OUT,REPO,read,write,key,verify
from review_energy_campaign import screen,full,report
WSL='/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab';PY='/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python'
def status(**d):write(OUT/'pipeline.json',dict(updated_at=time.time(),**d))
def existing():
    p=subprocess.run(['wsl','-d','Ubuntu','--','ps','-eo','pid=,args='],capture_output=True,text=True)
    if p.returncode:raise RuntimeError('CannotinspectWSL,noduplicateworker')
    return [s for s in p.stdout.splitlines() if 'python' in s and 'energy_campaign_worker.py' in s]
def schedule(tasks,stage):
    pending=[]
    for t in tasks:
        path=OUT/'tasks'/(key(t)+'.json');write(path,t)
        if (OUT/'jobs'/(key(t)+'.json')).exists():verify(t)
        else:pending.append((t,path))
    active=[];done=len(tasks)-len(pending)
    try:
        while pending or active:
            for item in list(active):
                p,t,log=item
                if p.poll() is None:continue
                log.close();active.remove(item)
                if p.returncode:raise RuntimeError('Workerfailed '+key(t)+';inspectjoblog;otherworkersifanyarekeptandadoptedonresume')
                verify(t);done+=1;report()
            ram=psutil.virtual_memory().available/2**30
            if pending and len(active)<2 and ram>=(1.25 if not active else 2.5):
                t,path=pending.pop(0);log=(OUT/'jobs'/(key(t)+'.log')).open('a');rel=path.relative_to(REPO).as_posix()
                p=subprocess.Popen(['wsl','-d','Ubuntu','--cd',WSL,'--',PY,'-u','reports/scripts/energy_campaign_worker.py','--task',rel],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW);active.append((p,t,log))
            status(status='running' if active else 'waiting_for_ram',stage=stage,completed=done,total=len(tasks),active=[dict(pid=p.pid,task=t) for p,t,_ in active],available_gib=ram)
            time.sleep(10)
    finally:
        for p,t,log in active:log.close()
def main():
    import msvcrt
    h=(OUT/'pipeline.lock').open('a+b')
    if h.tell()==0:h.write(b'0');h.flush()
    h.seek(0);msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
    if (OUT/'pipeline.json').exists() and read(OUT/'pipeline.json').get('status') in ('complete_screen_rejected','complete_full_review'):return
    while existing():status(status='adopting_existing_workers');time.sleep(20)
    (OUT/'jobs').mkdir(exist_ok=True);p=read(OUT/'plan.json')
    tasks=[read(path) for path in sorted((OUT/'tasks').glob('integration__*.json'))];schedule(tasks,'integration')
    tasks=[dict(c,group='screen',arm=a,steps=8640) for a in p['arms'] for c in p['screen']];schedule(tasks,'screen_full_episodes')
    if not screen():status(status='complete_screen_rejected',completed=8,total=8,reason='Predeclaredcombinedfailed;retainablations,noposthocpromotion');return
    tasks=[]
    for c in p['training']:
        if c not in p['screen']:tasks.append(dict(c,group='A',arm='combined',steps=8640))
    for c in p['regression']:
        for a in ('V12','combined'):tasks.append(dict(c,group='B_exposed_regression',arm=a,steps=8640))
    schedule(tasks,'full_A30_B9');full();status(status='complete_full_review',completed=len(tasks),total=len(tasks),passed=read(OUT/'full_review.json')['passed'],independent_C_still_required=True)
    # No largepaperbuild pertrial and no automaticnotebook/controllerpromotion.
if __name__=='__main__':
    try:main()
    except Exception as e:status(status='failed',error=repr(e));raise

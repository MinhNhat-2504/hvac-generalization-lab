"""Run locked development and new-building studies in parallel, at most8 workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path('experiments/runs/paper_lastmile_20261109')
FRESH=Path('experiments/runs/paper_final_transfer_20261109')
DEV=Path('experiments/runs/paper_full_factorial_20261109')

def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def acquire_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True);handle=path.open('a+b')
    if os.name=='nt':
        import msvcrt
        handle.seek(0);handle.write(b' ');handle.flush();handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:handle.close();raise RuntimeError('another coordinator is alive')
    else:
        import fcntl
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:handle.close();raise RuntimeError('another coordinator is alive')
    return handle

def live_workers(repo,root):
    import psutil
    path=repo/root/'status.json';alive=[]
    if path.exists():
        for item in read(path).get('active',[]):
            try:
                proc=psutil.Process(item['pid'])
                if proc.status() in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):continue
                if 'created' in item and proc.create_time()!=item['created']:continue
                command=' '.join(proc.cmdline())
                if 'run_paper_full_factorial.py' in command or 'run_paper_final_transfer.py' in command:alive.append(proc.pid)
            except psutil.NoSuchProcess:pass
    return alive

def live_pipelines(repo):
    """Include smoke/generation children that have not written worker status yet."""
    import psutil
    names={'run_paper_lastmile.py','run_paper_full_factorial.py','run_paper_final_transfer.py'}
    found=[]
    for proc in psutil.process_iter(['pid','cmdline']):
        if proc.pid==os.getpid():continue
        try:
            args=proc.info.get('cmdline') or []
            if not any(Path(arg).name in names for arg in args):continue
            if proc.status() in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):continue
            if Path(proc.cwd()).resolve()==repo.resolve():found.append(proc.pid)
        except psutil.NoSuchProcess:continue
        except psutil.AccessDenied:
            if any(Path(arg).name in names for arg in (proc.info.get('cmdline') or [])):
                raise RuntimeError('cannot prove a prior pipeline is stopped; inspect PID '+str(proc.pid))
    return found

def bundle(repo,script,output,final=False):
    if output.exists():
        import zipfile
        with zipfile.ZipFile(output) as z:
            manifest=read_manifest(z)
            for n,h in manifest['files_sha256'].items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('existing bundle corrupted')
            root=FRESH if final else DEV;review=(root/'verified_review.json').as_posix()
            if manifest['files_sha256'].get(review)!=sha(repo/review):raise ValueError('existing bundle review differs; preserve and inspect')
        print('EXISTING_BUNDLE_VERIFIED',output,flush=True);return
    cmd=[sys.executable,'-u',script]
    cmd+=['collect','--output',str(output)] if final else ['--collect',str(output)]
    subprocess.run(cmd,cwd=repo,check=True)

def read_manifest(z):
    for n in ('manifest.json','MANIFEST.json'):
        if n in z.namelist():return json.loads(z.read(n))
    raise ValueError('bundle manifest missing')

def fresh_pipeline(repo,destination):
    script='reports/scripts/run_paper_final_transfer.py'
    for stage in ('smoke','generate'):
        subprocess.run([sys.executable,'-u',script,stage],cwd=repo,check=True)
    subprocess.run([sys.executable,'-u',script,'run','--workers','8','--workers-file',str(repo/ROOT/'fresh_workers.json'),'--min-free-gib','8'],cwd=repo,check=True)
    subprocess.run([sys.executable,'-u',script,'review'],cwd=repo,check=True)
    bundle(repo,script,destination/'hvac-paper-final-transfer-results.zip',True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle-dir',type=Path,required=True);p.add_argument('--fresh-pipeline',action='store_true')
    a=p.parse_args();repo=Path(__file__).resolve().parents[2];os.chdir(repo);destination=a.bundle_dir.resolve();destination.mkdir(parents=True,exist_ok=True)
    if a.fresh_pipeline:fresh_pipeline(repo,destination);return
    root=repo/ROOT;lock=acquire_lock(root/'coordinator.lock')
    processes={};logs=[]
    try:
        if live_pipelines(repo) or live_workers(repo,DEV) or live_workers(repo,FRESH):raise RuntimeError('previous pipeline/smoke/generator/workers still active; inspect progress before restarting coordinator')
        # Lock all methods before either new development outcome or fresh generation.
        subprocess.run([sys.executable,'-u','reports/scripts/run_paper_final_transfer.py','plan'],cwd=repo,check=True)
        write(root/'fresh_workers.json',dict(workers=4))
        for label,cmd in (
            ('development',[sys.executable,'-u','reports/scripts/run_paper_full_factorial.py','--workers','4','--min-free-gib','8']),
            ('new_buildings',[sys.executable,'-u',str(Path(__file__).resolve()),'--fresh-pipeline','--bundle-dir',str(destination)])):
            log=(root/(label+'.log')).open('a');logs.append(log)
            processes[label]=subprocess.Popen(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
        collected=False
        while any(p.poll() is None for p in processes.values()):
            dev=processes['development'].poll()
            if dev is not None and not live_workers(repo,DEV):
                write(root/'fresh_workers.json',dict(workers=8))
                if dev==0 and not collected:
                    bundle(repo,'reports/scripts/run_paper_full_factorial.py',destination/'hvac-paper-full-factorial-results.zip')
                    collected=True
            write(root/'status.json',dict(status='running',updated_at=datetime.now(timezone.utc).isoformat(),
                processes={n:dict(pid=p.pid,returncode=p.poll()) for n,p in processes.items()},
                development=read(repo/DEV/'status.json') if (repo/DEV/'status.json').exists() else {'status':'starting'},
                new_buildings=read(repo/FRESH/'status.json') if (repo/FRESH/'status.json').exists() else {'status':'integration_or_generation'},
                max_workers=8,selection='All fixed; fresh does not select from development outcomes'))
            time.sleep(5)
        if processes['development'].returncode==0 and not collected:
            bundle(repo,'reports/scripts/run_paper_full_factorial.py',destination/'hvac-paper-full-factorial-results.zip')
        codes={n:p.returncode for n,p in processes.items()}
        write(root/'status.json',dict(status='complete_verified' if all(c==0 for c in codes.values()) else 'failed',returncodes=codes,updated_at=datetime.now(timezone.utc).isoformat(),
            scope='40development+96new-building full episodes;9integration episodes excluded. No notebook or paper efficacy changes until local audit.'))
        if any(c!=0 for c in codes.values()):raise RuntimeError('one pipeline failed; inspect development.log/new_buildings.log, completed evidence is preserved')
        print('LASTMILE_BOTH_STUDIES_COMPLETE_VERIFIED',flush=True)
    finally:
        for log in logs:log.close()
        lock.close()
if __name__=='__main__':main()

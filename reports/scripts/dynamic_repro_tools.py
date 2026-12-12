"""Collect exact dynamic64 geometry and replay fixed first/last buildings.

Technical reproducibility only, chosen by a fixed rule after outcomes were
viewed. No new efficacy samples, controller tuning or original-run overwrite.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
import argparse,hashlib,json,math,subprocess,sys,time,zipfile
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
OLD=REPO/'experiments/runs/paper_dynamic_study_20261109'
RUN=REPO/'experiments/runs/paper_dynamic_repro_20261110'
CONTRACT=REPO/'reports/paper_submission/generated/dynamic_repro/expected_contract.json'
sys.path[:0]=[str(REPO),str(REPO/'reports/scripts')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)

def checks():
    c=read(CONTRACT)
    for n,h in c['original_metadata_sha256'].items():
        if sha(REPO/n)!=h:raise ValueError('original metadata changed '+n)
    p=read(OLD/'protocol.json');cohort=read(OLD/'cohort.json')
    for n,h in {**p['preserved_frozen_sha256'],**p['source_sha256'],**p['input_sha256'],**cohort['input_sha256']}.items():
        if sha(REPO/n)!=h:raise ValueError('frozen source/raw input differs '+n)
    for n,h in c['reference_result_sha256'].items():
        if sha(REPO/n)!=h:raise ValueError('original reference result changed '+n)
    return c,p,cohort

def bundle(output,files,status,extra):
    files=sorted(set(Path(p) for p in files));hashes={p.relative_to(REPO).as_posix():sha(p) for p in files}
    manifest=dict(status=status,files_sha256=hashes,contract_sha256=sha(CONTRACT),**extra)
    if output.exists():
        with zipfile.ZipFile(output) as z:
            if json.loads(z.read('manifest.json'))!=manifest:raise ValueError('preserve existing different bundle')
            for n,h in hashes.items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('existing bundle hash differs')
        print('EXISTING_REPRO_BUNDLE_VERIFIED',output,sha(output),flush=True);return
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(REPO).as_posix())
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(output) as z:
        for n,h in hashes.items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('collected payload hash differs')
    print('REPRO_BUNDLE_VERIFIED',output,sha(output),flush=True)

def collect_geometry(output):
    c,_,cohort=checks()
    files=[REPO/n for n in cohort['input_sha256']]+[OLD/n for n in ('protocol.json','selection.json','cohort.json')]+[CONTRACT]
    bundle(output,files,'exact_dynamic64_geometry_and_metadata',dict(raw_geometry_files=len(cohort['input_sha256']),original_bundle_sha256=c['original_bundle_sha256'],new_efficacy=False))

def prepare():
    c,_,_=checks();RUN.mkdir(parents=True,exist_ok=True)
    for n in ('protocol.json','selection.json','cohort.json'):
        dst=RUN/n;src=OLD/n
        if dst.exists() and dst.read_bytes()!=src.read_bytes():raise ValueError('preserve replay metadata')
        if not dst.exists():dst.write_bytes(src.read_bytes())
    plan=dict(status='technical_replay_plan',contract_sha256=sha(CONTRACT),worker_sha256=sha(__file__),tasks=c['replay_tasks'],selection='First and last accepted building IDs in sorted original cohort; both reused weather windows; full and selected_predictive. Fixed after efficacy outcomes were viewed; not independent validation.',source='Unmodified original runner; only output root rebound to a distinct replay directory. Shared raw inputs remain read-only.',max_workers=2)
    p=RUN/'replay_plan.json'
    if p.exists() and read(p)!=plan:raise ValueError('replay plan changed')
    if not p.exists():write(p,plan)
    return plan

def compare(original,replayed):
    if original['task']!=replayed['task']:raise ValueError('replay task differs')
    a=original['rows'];b=replayed['rows']
    if len(a)!=len(b):raise ValueError('replay is short')
    maximum=0.;first=None
    for i,(x,y) in enumerate(zip(a,b)):
        if x[0]!=y[0] or x[5]!=y[5]:raise ValueError('replay clock/occupancy differs')
        difference=max(abs(float(v)-float(w)) for v,w in zip(x[1:5],y[1:5]));maximum=max(maximum,difference)
        if x!=y and first is None:first=i
    exact=a==b and original['means']==replayed['means'] and original['morning']==replayed['morning'] and original['tail']==replayed['tail']
    return dict(exact=exact,steps=len(a),maximum_scalar_absolute_difference=maximum,first_scalar_difference_step=first,
                scope='Technical replay on the same server/input/software, not new efficacy or held-out validation. Runtime counters may differ and are excluded from exact-equality comparison.')

def paths(t):
    import run_paper_dynamic_study as r
    key=r.name(t);return OLD/'jobs'/(key+'.result.json'),RUN/'jobs'/(key+'.result.json'),RUN/'jobs'/(key+'.replay_check.json')

def replay_job(index):
    plan=prepare();t=plan['tasks'][index]
    import run_paper_dynamic_study as r
    prior=r.RUN;r.RUN=RUN
    try:
        r.job(t)
        original,out,check=paths(t);d=r.validate(t,read(out));a=read(original);result=compare(a,d)
        result.update(original_result_sha256=sha(original),replay_result_sha256=sha(out),replay_plan_sha256=sha(RUN/'replay_plan.json'),task=t)
        write(check,result)
        if not result['exact']:raise ValueError('technical replay differs; inspect saved report, do not reinterpret as efficacy')
        print('EXACT_TECHNICAL_REPLAY',index,result['steps'],flush=True)
    finally:r.RUN=prior

def run(workers,min_free):
    import psutil
    from run_paper_lastmile import acquire_lock
    plan=prepare();lock=acquire_lock(RUN/'scheduler.lock');active=[];pending=[];done=0
    (RUN/'jobs').mkdir(exist_ok=True)
    if (RUN/'status.json').exists():
        for i in read(RUN/'status.json').get('active',[]):
            try:
                proc=psutil.Process(i['pid'])
                if proc.create_time()==i['created'] and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):raise RuntimeError('previous replay child alive '+str(proc.pid))
            except psutil.NoSuchProcess:pass
    for index,t in enumerate(plan['tasks']):
        a,b,c=paths(t)
        if c.exists() and b.exists():
            result=compare(read(a),read(b));old=read(c)
            if not result['exact'] or not old['exact'] or old['replay_result_sha256']!=sha(b):raise ValueError('invalid cached replay')
            done+=1
        else:pending.append(index)
    try:
        while pending or active:
            for i in list(active):
                code=i['proc'].poll()
                if code is None:continue
                i['log'].close();active.remove(i)
                if code:raise RuntimeError('replay child failed: index'+str(i['index']))
                done+=1
            while pending and len(active)<workers and psutil.virtual_memory().available>=min_free*2**30:
                index=pending.pop(0);log=(RUN/'jobs'/('replay_'+str(index)+'.log')).open('a',encoding='utf-8')
                proc=subprocess.Popen([sys.executable,'-u',__file__,'job','--index',str(index)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(index=index,proc=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            write(RUN/'status.json',dict(status='running',completed=done,total=8,active=[dict(index=i['index'],pid=i['proc'].pid,created=i['created']) for i in active],updated_at=time.time()))
            time.sleep(3)
    except BaseException as e:
        for i in active:
            if i['proc'].poll() is None:i['proc'].terminate()
            i['proc'].wait();i['log'].close()
        write(RUN/'status.json',dict(status='failed',completed=done,total=8,active=[],error=repr(e),updated_at=time.time()));raise
    finally:lock.close()
    write(RUN/'status.json',dict(status='complete_exact_replay',completed=8,total=8,active=[],updated_at=time.time()))

def collect_replay(output):
    plan=prepare();reports=[]
    for t in plan['tasks']:
        a,b,c=paths(t)
        if not b.exists() or not c.exists() or not read(c)['exact'] or not compare(read(a),read(b))['exact']:raise ValueError('eight exact replays required')
        reports.append(read(c))
    write(RUN/'verified_review.json',dict(status='eight_exact_technical_replays_verified',jobs=8,steps=8*8640,contract_sha256=sha(CONTRACT),checks=reports,scope='Technical replay after outcome access; not independent efficacy.'))
    files=[p for p in RUN.rglob('*') if p.is_file() and p.suffix in ('.json','.log')]+[CONTRACT]
    bundle(output,files,'exact_dynamic64_technical_replay_results',dict(jobs=8,new_efficacy=False))

def main():
    os.chdir(REPO);p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['geometry','plan','run','job','collect']);p.add_argument('--output',type=Path);p.add_argument('--index',type=int);p.add_argument('--workers',type=int,default=2);p.add_argument('--min-free-gib',type=float,default=8);a=p.parse_args()
    if not 1<=a.workers<=2 or a.min_free_gib<8:raise ValueError('resource limit invalid')
    if a.stage=='geometry':collect_geometry(a.output.resolve())
    elif a.stage=='plan':prepare()
    elif a.stage=='run':run(a.workers,a.min_free_gib)
    elif a.stage=='job':
        if a.index is None or not 0<=a.index<8:raise ValueError('job index invalid')
        replay_job(a.index)
    elif a.stage=='collect':collect_replay(a.output.resolve())
if __name__=='__main__':main()

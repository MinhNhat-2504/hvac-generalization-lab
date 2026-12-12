"""Resume eight post-hoc memory branches and a fixed twelve-job baseline budget."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

RUN=Path('experiments/runs/paper_strengthening_20261108')
PLAN=Path('reports/paper_submission/generated/strengthening/plan.json')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data);tmp.replace(p)
def locked_write(p,d):
    if p.exists():
        if read(p)!=d:raise ValueError('existing lock differs: '+str(p))
    else:write(p,d)

def check_sources(repo,plan):
    original=repo/'experiments/runs/paper_confirmation_20261106/protocol.json'
    if sha(original)!=plan['original_protocol_sha256']:raise ValueError('original protocol mismatch')
    cohort=original.with_name('cohort.json')
    if sha(cohort)!=plan['cohort_sha256']:raise ValueError('original cohort mismatch')
    hashes={**read(original)['source_sha256'],**plan['code_sha256'],**plan['cohort_input_sha256']}
    for name,h in hashes.items():
        p=(repo/name).resolve()
        if not p.is_relative_to(repo) or sha(p)!=h:raise ValueError('locked source changed '+name)

def baseline_jobs(repo,plan):
    from run_request_baseline_pilot import create_protocol,canonical
    root=repo/RUN;items=[]
    for number,config in enumerate(plan['baseline_grid']):
        folder=root/'baseline'/config['label'];pp=folder/'protocol.json'
        protocol=create_protocol(repo,4032)
        protocol['baseline_settings'].update({k:v for k,v in config.items() if k!='label'})
        protocol['tasks']=[t for t in protocol['tasks'] if number==0 or t['policy']=='request_pressure']
        protocol['strengthening_plan_sha256']=sha(repo/PLAN)
        locked_write(pp,protocol);fingerprint=sha(pp)
        for task in protocol['tasks']:
            key='__'.join(task[k] for k in ('building','weather','policy'))
            result=folder/(key+'.result.json');descriptor=folder/(key+'.job.json')
            locked_write(descriptor,dict(task=task,protocol_path=str(pp),protocol_sha256=fingerprint,result_path=str(result)))
            items.append(dict(kind='baseline',key=config['label']+'__'+key,result=result,
                descriptor=descriptor,task=task,fingerprint=fingerprint))
    return items

def validate(item,plan,repo):
    d=read(item['result'])
    if item['kind']=='baseline':
        from run_request_baseline_pilot import valid_result
        valid_result(d,item['task'],item['fingerprint'])
    else:
        p=item['result'].parent/'protocol.json';protocol=read(p)
        if (d.get('status')!='matched_state_factorial_verified' or d.get('sham_exact_steps')!=144
            or d.get('reference_morning_reproduced') is not True or d['protocol_sha256']!=sha(p)
            or protocol['selection_plan_sha256']!=sha(repo/PLAN)
            or protocol['script_sha256']!=plan['worker_sha256']):raise ValueError('memory result gate failed')
        selected=plan['cases'][item['key']]
        if protocol['case']!=selected['building']+'/'+selected['weather'] or protocol['date']!=selected['date']:raise ValueError('wrong selected case')
        if read(item['result'].parent/'sham.json')!=read(item['result'].parent/'control.json'):raise ValueError('sham differs')
        import math
        rows_by_arm={name:read(item['result'].parent/(name+'.json')) for name in plan['arms']}
        for name,rows in rows_by_arm.items():
            if len(rows)!=144:raise ValueError('short continuation')
            for i,row in enumerate(rows):
                if row['step']!=i or row['epoch']!=selected['branch_epoch']+300*i:raise ValueError('branch clock changed')
                if any(not math.isfinite(row[k]) for k in ('reward','comfort','energy','carbon')):raise ValueError('nonfinite branch score')
                if not math.isclose(-row['reward'],row['comfort']+row['energy']+row['carbon'],rel_tol=1e-6,abs_tol=1e-8):raise ValueError('branch reward decomposition')
            metrics=dict(morning_comfort=sum(x['comfort'] for x in rows[:24])/24,
                         loss_12h=-sum(x['reward'] for x in rows)/144,
                         comfort_12h=sum(x['comfort'] for x in rows)/144)
            for k,v in metrics.items():
                if not math.isclose(v,d['metrics'][name][k],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('branch metric differs')
        if not math.isclose(d['metrics']['control']['morning_comfort'],selected['reference_morning_comfort'],rel_tol=0,abs_tol=1e-9):raise ValueError('original morning not reproduced')

def review(repo,plan,items):
    import statistics,math
    branches={}
    for item in items:
        validate(item,plan,repo)
        if item['kind']=='memory':
            d=read(item['result']);control=d['metrics']['control']['morning_comfort']
            branches[item['key']]=dict(selection=plan['cases'][item['key']],metrics=d['metrics'],
                comfort_delta={a:m['morning_comfort']-control for a,m in d['metrics'].items()},
                comfort_change_pct={a:(100*(m['morning_comfort']/control-1) if control>0 else None) for a,m in d['metrics'].items()},
                morning_interaction=d['morning_interaction'])
    reference={};configs={}
    for item in items:
        if item['kind']!='baseline':continue
        d=read(item['result']);t=d['task'];case=t['building']+'/'+t['weather']
        if t['policy']=='V10':reference[case]=d['means']
        if t['policy']=='request_pressure':configs.setdefault(item['key'].split('__')[0],{})[case]=d['means']
    summary={}
    for name,cases in configs.items():
        eligible=all(m['comfort']<=reference[c]['comfort']+1e-12 for c,m in cases.items())
        summary[name]=dict(cases=cases,comfort_eligible=eligible,mean_loss=statistics.mean(x['loss'] for x in cases.values()),
            total_change_pct=100*(statistics.mean(x['loss'] for x in cases.values())/statistics.mean(x['loss'] for x in reference.values())-1))
    eligible=sorted((d['mean_loss'],name) for name,d in summary.items() if d['comfort_eligible'])
    report=dict(status='strengthening_complete_verified',selection_plan_sha256=sha(repo/PLAN),memory=branches,
        baseline=summary,development_only_choice=eligible[0][1] if eligible else None,
        scope='All outcomes retained; post-hoc selected mornings and development-only parameter sensitivity. No new independent efficacy test or notebook export.',notebook_exported=False)
    write(repo/RUN/'verified_review.json',report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--min-free-gib',type=float,default=8.)
    p.add_argument('--job',type=Path)
    a=p.parse_args();repo=Path(__file__).resolve().parents[2];os.chdir(repo)
    sys.path[:0]=[str(repo),str(Path(__file__).resolve().parent)]
    plan=read(repo/PLAN);check_sources(repo,plan)
    if a.job:
        from run_request_baseline_pilot import run_job
        run_job(repo,a.job.resolve());return
    import psutil
    root=repo/RUN;root.mkdir(parents=True,exist_ok=True);status=root/'status.json'
    if status.exists():
        old=read(status)
        for process in old.get('active',[]):
            try:
                proc=psutil.Process(process['pid'])
                if (proc.create_time()==process['created'] and proc.is_running()
                    and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD)):
                    raise RuntimeError('previous worker remains active; do not duplicate')
            except psutil.NoSuchProcess:pass
    items=[dict(kind='memory',key=k,result=root/'memory'/k/'result.json') for k in plan['cases']]
    items+=baseline_jobs(repo,plan);queue=[];done=0;active=[]
    for item in items:
        if item['result'].exists():validate(item,plan,repo);done+=1
        else:queue.append(item)
    while queue or active:
        for item in list(active):
            code=item['process'].poll()
            if code is None:continue
            item['log'].close();active.remove(item)
            if code!=0:
                write(status,dict(status='failed',completed=done,total=20,error=item['key'],
                    active=[dict(pid=x['process'].pid,created=x['created'],key=x['key']) for x in active]))
                raise RuntimeError('worker failed; inspect '+item['key']+' log; other jobs remain alive')
            validate(item,plan,repo);done+=1
        available=psutil.virtual_memory().available/2**30
        if queue and len(active)<a.workers and available>=a.min_free_gib:
            item=queue.pop(0);log=(root/(item['key']+'.log')).open('a')
            if item['kind']=='memory':
                cmd=[sys.executable,'-u','reports/scripts/isolate_memory_expanded.py','--case',item['key'],'--plan',str(repo/PLAN),'--output',str(item['result'].parent)]
            else:cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--job',str(item['descriptor'])]
            process=subprocess.Popen(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
            active.append(dict(item,process=process,log=log,created=psutil.Process(process.pid).create_time()))
        write(status,dict(status='running' if active else 'waiting_for_memory' if queue else 'reviewing',completed=done,total=20,
            active=[dict(pid=x['process'].pid,created=x['created'],key=x['key']) for x in active],available_gib=available,
            updated_at=datetime.now(timezone.utc).isoformat(),selection_plan_sha256=sha(repo/PLAN)))
        if queue or active:time.sleep(3)
    check_sources(repo,plan);review(repo,plan,items)
    write(status,dict(status='complete_verified',completed=20,total=20,active=[],selection_plan_sha256=sha(repo/PLAN)))
    print('STRENGTHENING_EIGHT_MEMORY_AND_TWELVE_BASELINE_JOBS_COMPLETE_VERIFIED',flush=True)

if __name__=='__main__':main()

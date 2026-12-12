"""Versioned continuation: finish old primary only, then screen V2, one worker."""
import argparse,subprocess,sys,time
from pathlib import Path
import psutil
import energy_campaign_worker as b
import round2_state_machine_v2 as model
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205'
OLD=b.REPO/'experiments/round2/state_machine_20261205'
def living(task):
    name=b.key(task)+'.json';found=[]
    for p in psutil.process_iter(['pid','cmdline']):
        cmd=p.info['cmdline'] or []
        if '--task' in cmd and any(Path(x).name==name for x in cmd) and any('run_round2_state_machine' in x for x in cmd):found.append(p)
    return found
def execute(t,root,script):
    path=root/'tasks'/(b.key(t)+'.json');b.write(path,t)
    for p in living(t):
        while p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:time.sleep(5)
    if (root/'jobs'/(b.key(t)+'.json')).exists():return
    while psutil.virtual_memory().available/2**30<1.25:time.sleep(15)
    log=root/(b.key(t)+'.continuation.log')
    with log.open('w') as f:subprocess.run([sys.executable,'-u',str(b.REPO/'reports/scripts'/script),'--task',str(path)],stdout=f,stderr=subprocess.STDOUT,check=True)
def summary(root,cases):
    import review_energy_campaign as r
    b.OUT=root;r.OUT=root;pairs=[]
    for c in cases:
        v=b.verify(dict(c,group='screen',arm='combined',steps=8640));pairs.append((r.cached_reference(c,v),v))
    report=r.summarize(pairs);report['gates']['each_case']=all(x['candidate']['loss']<=x['reference']['loss']*1.02+1e-6 for x in report['cases']);report['passed']=all(report['gates'].values())
    b.write(root/'primary_review.json',report);return report
def worker(path):
    plan=b.read(OUT/'intervention_plan.json')
    for name,h in plan['code_sha256'].items():assert b.sha(b.REPO/name)==h
    holders=[];events=[]
    def factory(parent):
        cls=model.make_policy(parent)
        def create(*args):
            p=cls(*args);holders.append(p);get=p.get_action
            def call(obs):
                a=get(obs);events.append(dict(step=p.step-1,mode=p.mode,lead=p.lead_steps));return a
            p.get_action=call;return p
        return create
    b.OUT=OUT;b.make_policy=factory;b.worker(path)
    if holders:
        p=holders[0];t=b.read(path);dest=OUT/'jobs'/b.key(t)
        b.write(dest.with_suffix('.states.json'),dict(counts=p.counts,events=events,lead_updates=p.lead_updates,resets=p.resets,safety_starts=p.safety_starts))
def run():
    old=b.read(OLD/'intervention_plan.json');primary=[dict(c,group='screen',arm='combined',steps=8640) for c in old['screen']]
    b.write(OLD/'execution_amendment.json',dict(reason='User explicitly requested finish primary10, skip unstarted ablations and prioritizeV2',original_plan_sha256=b.sha(OLD/'intervention_plan.json'),skipped=[t for t in old['tasks'] if t['group']=='screen' and t['arm']!='combined'],preserve_all_results=True))
    try:
        for i,t in enumerate(primary):
            b.write(OUT/'status.json',dict(status='finishing_v1_primary',completed=i,total=10,task=t));execute(t,OLD,'run_round2_state_machine.py')
        oldreport=summary(OLD,old['screen']);b.write(OLD/'status.json',dict(status='complete_primary_only',completed=10,total=10,ablations_skipped=True,passed=oldreport['passed']))
        plan=b.read(OUT/'intervention_plan.json')
        for i,t in enumerate(plan['tasks']):
            b.write(OUT/'status.json',dict(status='running',completed=i,total=len(plan['tasks']),task=t));execute(t,OUT,'run_round2_state_machine_v2.py')
        result=summary(OUT,plan['screen']);b.write(OUT/'status.json',dict(status='complete_verified',completed=len(plan['tasks']),total=len(plan['tasks']),passed=result['passed']))
    except Exception as e:
        b.write(OUT/'status.json',dict(status='failed',error=repr(e)));raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);a=ap.parse_args();worker(a.task) if a.task else run()

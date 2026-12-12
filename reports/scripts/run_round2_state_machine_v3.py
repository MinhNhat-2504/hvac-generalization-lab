"""Queued V3 screen: wait for complete V2, choose predeclared fallback branch, one worker."""
import argparse,subprocess,sys,time
from pathlib import Path
import psutil
import energy_campaign_worker as b
import importlib
OUT=b.REPO/'experiments/round2/state_machine_v3_20261205'
V2=b.REPO/'experiments/round2/state_machine_v2_20261205'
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
        cls=importlib.import_module(b.read(OUT/'selection.json')['module']).make_policy(parent)
        def create(*args):
            p=cls(*args);holders.append(p);get=p.get_action
            def call(obs):
                a=get(obs);events.append(dict(step=p.step-1,mode=p.mode,lead=p.lead_steps));return a
            p.get_action=call;return p
        return create
    b.OUT=OUT;b.make_policy=factory;b.worker(path)
    if holders:
        p=holders[0];t=b.read(path);dest=OUT/'jobs'/b.key(t)
        b.write(dest.with_suffix('.states.json'),dict(counts=p.counts,events=events,lead_updates=p.lead_updates,resets=p.resets,safety_starts=p.safety_starts,fallback_receipts=p.tracker.receipts,fallback_triggered=p.tracker.fallback))
def select_variant(review):
    # Development selection rule locked before V2 completes; never policy climate input.
    bad=[]
    for climate in ('fairbanks','phoenix'):
        cases=[x for x in review['cases'] if x['weather'].split('_')[0]==climate]
        assert len(cases)==2
        loss=sum(x['candidate']['loss'] for x in cases)>sum(x['reference']['loss'] for x in cases)*1.02+2e-6
        comfort=sum(x['candidate']['comfort'] for x in cases)>sum(x['reference']['comfort'] for x in cases)*1.02+2e-6
        if loss or comfort:bad.append(climate)
    return dict(module='round2_state_machine_v3_fallback' if bad else 'round2_state_machine_v3',triggering_climates=bad,policy_uses_climate_id=False)

def run():
    import os
    lock=OUT/'scheduler.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+') as handle:
        if os.name=='posix':
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            while True:
                state=b.read(V2/'status.json')
                if state['status']=='failed':raise RuntimeError('V2 failed; V3 will not launch')
                if state['status']=='complete_verified':break
                b.write(OUT/'status.json',dict(status='waiting_for_v2',completed=0,total=14,v2_completed=state.get('completed'),v2_total=state.get('total')));time.sleep(15)
            plan=b.read(OUT/'intervention_plan.json')
            for name,h in plan['code_sha256'].items():assert b.sha(b.REPO/name)==h,name
            selection=select_variant(b.read(V2/'primary_review.json'));selection['v2_review_sha256']=b.sha(V2/'primary_review.json')
            if (OUT/'selection.json').exists():assert b.read(OUT/'selection.json')==selection
            else:b.write(OUT/'selection.json',selection)
            for i,t in enumerate(plan['tasks']):
                b.write(OUT/'status.json',dict(status='running',completed=i,total=len(plan['tasks']),task=t,selected=selection['module']));execute(t,OUT,'run_round2_state_machine_v3.py')
            result=summary(OUT,plan['screen'])
            # V2 is a second matched-clock control, never substituted for V12's primary gates.
            import review_energy_campaign as r
            pairs=[]
            for c in plan['screen']:
                task=dict(c,group='screen',arm='combined',steps=8640)
                b.OUT=V2;old=b.verify(task);old['cached_path']=str((V2/'jobs'/b.key(task)).with_suffix('.csv'))
                b.OUT=OUT;new=b.verify(task);pairs.append((old,new))
            b.write(OUT/'versus_v2_review.json',r.summarize(pairs))
            if result['passed']:
                import round2_delivery as delivery
                artifact=b.REPO/'experiments/round2/v13_v3_delivery_20261205'
                model=b.REPO/'reports/scripts'/(selection['module']+'.py')
                if not (artifact/'shard_plan.json').exists():delivery.prepare(model,artifact)
            b.write(OUT/'status.json',dict(status='complete_verified',completed=len(plan['tasks']),total=len(plan['tasks']),passed=result['passed'],uploads=0,leaderboard_submitted=False,occupied_factorial_started=False))
        except Exception as e:
            b.write(OUT/'status.json',dict(status='failed',error=repr(e)));raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);a=ap.parse_args();worker(a.task) if a.task else run()

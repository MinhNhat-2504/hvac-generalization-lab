"""Resource-limited, resumable ten-case development screen."""
import argparse,subprocess,sys,time
from pathlib import Path
import psutil
import energy_campaign_worker as b
import round2_climate_setback
OUT=b.REPO/'experiments/round2/climate_setback_20261205'
def worker(path):
    plan=b.read(OUT/'intervention_plan.json')
    for name,digest in plan['code_sha256'].items():assert b.sha(b.REPO/name)==digest
    b.OUT=OUT;b.make_policy=round2_climate_setback.make_policy;b.worker(path)
def run():
    plan=b.read(OUT/'intervention_plan.json');tasks=plan['tasks']
    for i,t in enumerate(tasks):
        path=OUT/'tasks'/(b.key(t)+'.json');b.write(path,t)
        if (OUT/'jobs'/(b.key(t)+'.json')).exists():continue
        while psutil.virtual_memory().available/2**30<1.25:
            b.write(OUT/'status.json',dict(status='waiting_for_ram',completed=i,total=len(tasks),task=t));time.sleep(15)
        b.write(OUT/'status.json',dict(status='running',completed=i,total=len(tasks),task=t))
        with (OUT/(b.key(t)+'.log')).open('w') as log:
            proc=subprocess.run([sys.executable,'-u',__file__,'--task',str(path)],stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            b.write(OUT/'status.json',dict(status='failed',completed=i,total=len(tasks),task=t));raise RuntimeError('Inspect task log; completed results preserved')
    import review_energy_campaign as r
    b.OUT=OUT;r.OUT=OUT;pairs=[]
    for c in plan['screen']:
        v=b.verify(dict(c,group='screen',arm='combined',steps=8640));pairs.append((r.cached_reference(c,v),v))
    result=r.summarize(pairs)
    result['gates']['each_case']=all(v['candidate']['loss']<=v['reference']['loss']*1.02+1e-6 for v in result['cases'])
    result['gates']['actual_changes']=any(b.verify(dict(c,group='screen',arm='combined',steps=8640))['policy_counts']['changed_steps'] for c in plan['screen'])
    result['passed']=all(result['gates'].values());result['scope']='Exposed 10-case development, NOT independent validation; no automatic export.'
    b.write(OUT/'review.json',result);b.write(OUT/'status.json',dict(status='complete_verified',completed=len(tasks),total=len(tasks),passed=result['passed']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path);a=p.parse_args();worker(a.task) if a.task else run()

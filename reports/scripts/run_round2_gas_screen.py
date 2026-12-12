"""Locked two-case screen, no automatic promotion or Kaggle export."""
import argparse,json,subprocess,sys
from pathlib import Path
import energy_campaign_worker as base
import round2_gas_policy
OUT=base.REPO/'experiments/round2/gas_screen_20261205'

def worker(task):
    p=base.read(OUT/'intervention_plan.json')
    for name,digest in p['code_sha256'].items():assert base.sha(base.REPO/name)==digest,name
    holders=[]
    def factory(parent):
        cls=round2_gas_policy.make_policy(parent)
        def create(*args,**kwargs):
            v=cls(*args,**kwargs);holders.append(v);return v
        return create
    base.OUT=OUT;base.make_policy=factory;base.worker(task)
    if holders:
        t=base.read(task);dest=OUT/'jobs'/base.key(t);d=base.read(dest.with_suffix('.json'));d['gas_counts']=holders[0].gas_counts;base.write(dest.with_suffix('.json'),d)

def run():
    p=base.read(OUT/'intervention_plan.json')
    for task in p['tasks']:
        path=OUT/'tasks'/(base.key(task)+'.json');base.write(path,task)
        if not (OUT/'jobs'/ (base.key(task)+'.json')).exists():
            base.write(OUT/'status.json',dict(status='running',task=task))
            log=OUT/(base.key(task)+'.log')
            with log.open('w') as f:subprocess.run([sys.executable,'-u',__file__,'--task',str(path)],stdout=f,stderr=subprocess.STDOUT,check=True)
    import review_energy_campaign as review
    review.OUT=OUT;base.OUT=OUT
    pairs=[]
    for c in p['screen']:
        t=dict(c,group='screen',arm='combined',steps=8640)
        d=base.verify(t);pairs.append((review.cached_reference(c,d),d))
    result=review.summarize(pairs)
    result['gates']['each_screen_case']=all(r['candidate']['loss']<=r['reference']['loss']*1.02+1e-6 for r in result['cases'])
    result['gates']['actual_intervention']=all(base.read(OUT/'jobs'/(base.key(dict(c,group='screen',arm='combined',steps=8640))+'.json'))['policy_counts']['changed_steps']>0 for c in p['screen'])
    result['passed']=all(result['gates'].values());base.write(OUT/'review.json',result)
    base.write(OUT/'status.json',dict(status='complete_verified',passed=result['passed'],scope='Exposed two-case screen only; no notebook export or automatic A/B expansion.'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);args=ap.parse_args()
    worker(args.task) if args.task else run()

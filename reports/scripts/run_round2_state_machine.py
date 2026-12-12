"""Queue state-machine screen after climate campaign, preserving all results."""
import argparse,csv,subprocess,sys,time
from pathlib import Path
import psutil
import energy_campaign_worker as b
import round2_state_machine
OUT=b.REPO/'experiments/round2/state_machine_20261205'
def worker(path):
    plan=b.read(OUT/'intervention_plan.json')
    for n,h in plan['code_sha256'].items():assert b.sha(b.REPO/n)==h
    holders=[];events=[]
    def factory(parent):
        cls=round2_state_machine.make_policy(parent)
        def create(*args):
            p=cls(*args);holders.append(p);get=p.get_action
            def traced(obs):
                a=get(obs);events.append(dict(step=len(events),mode=p.mode,lead_steps=p.lead_steps,core_calls=p.counts['OCCUPIED'],resets=p.resets,safety_starts=p.safety_starts));return a
            p.get_action=traced;return p
        return create
    b.OUT=OUT;b.make_policy=factory;b.worker(path)
    if holders:
        t=b.read(path);dest=OUT/'jobs'/b.key(t)
        b.write(dest.with_suffix('.states.json'),dict(counts=holders[0].counts,events=events,resets=holders[0].resets,transitions=holders[0].transitions))
def run():
    plan=b.read(OUT/'intervention_plan.json');other=b.REPO/'experiments/round2/climate_setback_20261205/status.json'
    while other.exists() and b.read(other).get('status') not in ('complete_verified','failed'):
        b.write(OUT/'status.json',dict(status='waiting_for_prior_campaign',completed=0,total=len(plan['tasks'])));time.sleep(15)
    for i,t in enumerate(plan['tasks']):
        dest=OUT/'jobs'/(b.key(t)+'.json');path=OUT/'tasks'/(b.key(t)+'.json');b.write(path,t)
        if dest.exists():continue
        while psutil.virtual_memory().available/2**30<1.25:
            b.write(OUT/'status.json',dict(status='waiting_for_ram',completed=i,total=len(plan['tasks'])));time.sleep(15)
        b.write(OUT/'status.json',dict(status='running',completed=i,total=len(plan['tasks']),task=t))
        with (OUT/(b.key(t)+'.log')).open('w') as f:p=subprocess.run([sys.executable,'-u',__file__,'--task',str(path)],stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:b.write(OUT/'status.json',dict(status='failed',task=t));raise RuntimeError('Worker failed; inspect log')
    import review_energy_campaign as r
    b.OUT=OUT;r.OUT=OUT;reports={}
    for arm,cases in [('combined',plan['screen']),('retain',plan['ablation']),('fixed',plan['ablation'])]:
        pairs=[]
        for c in cases:
            v=b.verify(dict(c,group='screen',arm=arm,steps=8640));pairs.append((r.cached_reference(c,v),v))
        reports[arm]=r.summarize(pairs)
    b.write(OUT/'review.json',dict(status='complete_verified',arms=reports,scope='Primary 10 exposed cases; mechanism ablations on two prespecified warm cases, not independent causal proof of original wrapper failure; no export.'))
    b.write(OUT/'status.json',dict(status='complete_verified',completed=len(plan['tasks']),total=len(plan['tasks']),primary_passed=reports['combined']['passed']))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path);a=ap.parse_args();worker(a.task) if a.task else run()

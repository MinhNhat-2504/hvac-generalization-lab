"""Ask/tell CMA-ES scaffold. No simulator or remote launch in this module."""
import argparse,hashlib,json,math,pickle
from pathlib import Path
import energy_campaign_worker as b
from round2_delivery import OUT
TUNE=OUT/'tuning'
NAMES=('off_margin_K','weekend_margin_K','initial_recovery_steps','recovery_margin_K')
BOUNDS=((3.,8.),(5.,12.),(12.,48.),(0.,.4))
def decode(x):
    assert len(x)==4 and all(math.isfinite(float(v)) and 0<=v<=1 for v in x)
    p={n:lo+float(v)*(hi-lo) for n,(lo,hi),v in zip(NAMES,BOUNDS,x)};p['initial_recovery_steps']=int(round(p['initial_recovery_steps']));return p
def parameterized_source(params):
    plan=b.read(TUNE/'plan.json') if (TUNE/'plan.json').exists() else {}
    model=b.REPO/plan.get('model_path','reports/scripts/round2_state_machine.py');s=model.read_text()
    for n,(lo,hi) in zip(NAMES,BOUNDS):assert lo<=params[n]<=hi
    start='self.lead_steps=36' if model.stem.endswith('_v2') else 'self.lead_steps=24'
    replacements={start:"self.lead_steps="+str(int(params['initial_recovery_steps'])),"margin=8 if mode=='WEEKEND' else 5":"margin="+repr(params['weekend_margin_K'])+" if mode=='WEEKEND' else "+repr(params['off_margin_K'])}
    if model.stem.endswith('_v2'):replacements['self.recovery=self.goal_core((lo,hi))']='self.recovery=self.goal_core((lo+'+repr(params['recovery_margin_K'])+',hi-'+repr(params['recovery_margin_K'])+'))'
    else:replacements['low,high=c._comfort_band']='low,high=c._comfort_band;low+='+repr(params['recovery_margin_K'])+';high-='+repr(params['recovery_margin_K'])
    for old,new in replacements.items():assert s.count(old)==1,old;s=s.replace(old,new)
    # Local recovery band only; OCCUPIED core is deliberately unchanged.
    compile(s,'parameterized_state_machine','exec');return s
def gate():
    plan=b.read(TUNE/'plan.json') if (TUNE/'plan.json').exists() else {}
    if 'model_sha256' in plan:assert b.sha(b.REPO/plan['model_path'])==plan['model_sha256'],'Tuning source changed'
    p=b.REPO/plan.get('screen_review','experiments/round2/state_machine_20261205/review.json')
    assert p.exists(),'No completed ten-case screen; tuning remains locked'
    r=b.read(p);v=r['arms']['combined'] if 'arms' in r else r;assert len(v['cases'])==10 and v['passed'],'Ten-case direction did not qualify'
    return b.sha(p)
def plan(model_path='reports/scripts/round2_state_machine.py',screen_review='experiments/round2/state_machine_20261205/review.json'):
    p=TUNE/'plan.json'
    if p.exists():return
    c=b.read(b.OUT/'plan.json')['training'];train=[x for x in c if x['building']=='building_train_1'];validation=[x for x in c if x['building']=='building_train_8']
    assert len(train)==len(validation)==5
    b.write(p,dict(status='prepared_locked_not_started',model_path=model_path,model_sha256=b.sha(b.REPO/model_path),screen_review=screen_review,train=train,validation=validation,bounds=dict(zip(NAMES,BOUNDS)),seed=20261205,popsize=6,generations=4,maximum_candidate_evaluations=24,maximum_training_episodes=120,selection='Train1 five climates; train8 exposed validation scored once on final selected candidate. Neither is independent test; fresh geometry/weather required after selection.',qualification='Whole ten-case state-machine screen must pass before optimizer initialization. No remote upload/rollout occurs in ask/tell. Recovery margin only, not an occupied-edge controller.'))
def ask():
    qualification=gate();p=b.read(TUNE/'plan.json');assert not (TUNE/'pending.json').exists(),'Finish current generation first'
    import cma
    state=TUNE/'optimizer.pkl'
    if state.exists():es=pickle.loads(state.read_bytes())
    else:es=cma.CMAEvolutionStrategy([.4,3/7,1/3,0.],.2,dict(bounds=[0,1],popsize=p['popsize'],seed=p['seed'],maxiter=p['generations'],verbose=-9))
    assert es.countiter<p['generations'],'Fixed budget exhausted'
    xs=es.ask();pending=[]
    for i,x in enumerate(xs):
        params=decode(x);source=parameterized_source(params);cid=f'g{es.countiter:02d}c{i:02d}';folder=TUNE/cid;folder.mkdir(exist_ok=True)
        (folder/'policy.py').write_text(source);pending.append(dict(id=cid,x=list(map(float,x)),params=params,source_sha256=b.sha(folder/'policy.py'),cases=p['train']))
    b.write(TUNE/'pending.json',dict(generation=es.countiter,qualification_sha256=qualification,candidates=pending));state.write_bytes(es.pickle_dumps())
def tell(result_file):
    gate();pending=b.read(TUNE/'pending.json');reports=b.read(result_file);scores=[]
    assert set(reports)=={c['id'] for c in pending['candidates']}
    for c in pending['candidates']:
        r=reports[c['id']];assert r['source_sha256']==c['source_sha256'];rs=r['cases'];assert len(rs)==5
        assert {(x['building'],x['weather']) for x in rs}=={(x['building'],x['weather']) for x in c['cases']}
        for x in rs:
            assert x['steps']==8640 and all(math.isfinite(x[k]) and x[k]>=0 for k in ('loss','comfort','baseline_loss','baseline_comfort'))
            trace=b.REPO/x['trace'];assert trace.is_relative_to(b.REPO) and b.sha(trace)==x['trace_sha256']
        loss=sum(x['loss'] for x in rs)/5;ref=sum(x['baseline_loss'] for x in rs)/5
        comfort=sum(x['comfort'] for x in rs)/5;cref=sum(x['baseline_comfort'] for x in rs)/5
        feasible=comfort<=cref*1.02+1e-6 and all(x['loss']<=x['baseline_loss']*1.02+1e-6 for x in rs)
        scores.append(loss/ref if feasible else 100+loss/ref)
    es=pickle.loads((TUNE/'optimizer.pkl').read_bytes());es.tell([c['x'] for c in pending['candidates']],scores)
    (TUNE/'optimizer.pkl').write_bytes(es.pickle_dumps());b.write(TUNE/f"generation_{pending['generation']:02d}.json",dict(pending=pending,scores=scores,result_sha256=b.sha(result_file)))
    (TUNE/'pending.json').unlink()
def main():
    global TUNE
    p=argparse.ArgumentParser();p.add_argument('command',choices=['plan','ask','tell']);p.add_argument('--results');p.add_argument('--root');a=p.parse_args()
    if a.root:TUNE=Path(a.root).resolve()/'tuning';assert TUNE.is_relative_to(b.REPO)
    if a.command=='plan':plan()
    elif a.command=='ask':ask()
    else:assert a.results;tell(a.results)
if __name__=='__main__':main()

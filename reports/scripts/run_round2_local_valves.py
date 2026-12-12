"""Replay all six-building prefixes; frozen collector, new signed valve arms."""
import argparse
import json
import subprocess
import sys
import time
from run_round2_reheat_cohort import REPO,ROOT,sha,write
from round2_local_valves import BRANCHES,REQUESTS,local_action

OUT=REPO/'experiments/round2/analysis/local_valve_response'
PARENT=OUT.parent/'reheat_cohort'
MODELS=OUT.parent/'grouped_reheat'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((PARENT/'protocol.json').read_text());review=json.loads((PARENT/'verified_review.json').read_text())
    assert review['status']=='complete_verified' and review['protocol_sha256']==sha(PARENT/'protocol.json')
    names=('round2_local_valves.py','test_round2_local_valves.py','run_round2_local_valves.py','review_round2_local_valves.py','round2_grouped_reheat.py','run_round2_reheat_cohort.py','round2_reheat_ladder.py')
    plan=dict(cases=old['cases'],seed=old['seed'],prefix_steps=882,branch_steps=7,branches=BRANCHES,requests=REQUESTS,
        manifest_sha256=old['manifest_sha256'],policy_sha256=old['policy_sha256'],sources={n:sha(REPO/'reports/scripts'/n) for n in names},
        parent_protocol_sha256=sha(PARENT/'protocol.json'),parent_review_sha256=sha(PARENT/'verified_review.json'),parent_cases=review['inputs'],
        model_review_sha256=sha(MODELS/'verified_review.json'),model_protocol_sha256=sha(MODELS/'protocol.json'),
        selection='Same predeclared 18 training scenarios/six buildings and earliest public-eligible unoccupied/arrival windows as parent. Replay all, not selected failures. No forced pump, replacement, outcome filter or new independent cohort claim. Native V12 and prefix timing unchanged.',
        interventions='Reference/sham/zero and signed +/- .01/.025/.05/.10 valve fraction (1/2.5/5/10 percentage points), clipped to [0,1] then encoded in native dtype. Record every requested arm, actual delivery and command aliases. All other commands fixed. Same copied thermal/boiler state and restored Python/NumPy/Numba RNG. Seven returned steps align six physical 5-30min effects with public labels after 10-35min.',
        evaluation='Frozen leave-one-building-out linear/saturating models from parent: no fitting/tuning/new deployment model. One row per unique delivered nonzero action per horizon, deduplicated by command only. Zero, sham and clipped duplicates retained as audit controls. Equal-building MAE plus equal-checkpoint-within-building sensitivity. Separate arrival/unoccupied/Phoenix/building/step direction/horizon.',
        gate='Prediction-only: saturating MAE <= .90*min(zero,linear) overall; <=1.05*min(zero,linear) at each available building and arrival/unoccupied/Phoenix; at least one unique nonzero dose at every selected state; zero/sham exact. Missing windows remain explicit. No local deployment gate inferred from outcome.',
        restrictions='Exposed training states reused and selected by public inputs. New local dose labels, not independent unseen-building confirmation. Private solver telemetry only for isolation/delivery audits, never model inputs or quality filters. Later SAT/water feedback measured. Background, V12 control, old sources/protocols/R1 PDF unchanged. No controller/notebook export.')
    plan=json.loads(json.dumps(plan));p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=plan:raise ValueError('Local response lock differs')
    else:write(p,plan)
    print('LOCAL_VALVE_PROTOCOL_LOCKED',sha(p),flush=True)

def verify_plan():
    p=json.loads((OUT/'protocol.json').read_text())
    for n,d in p['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=d:raise ValueError('Locked source differs: '+n)
    assert sha(ROOT/'manifest.json')==p['manifest_sha256'] and sha(ROOT/'policies/V12.py')==p['policy_sha256']
    assert sha(PARENT/'protocol.json')==p['parent_protocol_sha256'] and sha(PARENT/'verified_review.json')==p['parent_review_sha256']
    assert sha(MODELS/'verified_review.json')==p['model_review_sha256'] and sha(MODELS/'protocol.json')==p['model_protocol_sha256']
    return p

def worker(index):
    # Configure a new module instance in this process; frozen collector files
    # and its original output directory are never edited or overwritten.
    import run_round2_reheat_cohort as collector
    collector.OUT=OUT;collector.BRANCHES=BRANCHES;collector.ladder_action=local_action;collector.verify_plan=verify_plan
    collector.worker(index)

def run():
    p=verify_plan();start=time.monotonic()
    for i,item in enumerate(p['cases']):
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
        if path.exists():
            assert json.loads(path.read_text())['protocol_sha256']==sha(OUT/'protocol.json');continue
        write(OUT/'status.json',dict(status='running',completed=i,total=18,case=key,updated_at=time.time(),elapsed_seconds=time.monotonic()-start))
        with (OUT/(key+'.log')).open('a') as log:code=subprocess.run([sys.executable,'-u',__file__,'worker','--index',str(i)],stdout=log,stderr=subprocess.STDOUT).returncode
        if code:
            write(OUT/'status.json',dict(status='failed',completed=i,total=18,case=key,error='Inspect worker log'));raise RuntimeError('Local worker failed '+key)
        print('LOCAL_VALVE_CASE_COMPLETE',i+1,'/18',key,flush=True)
    write(OUT/'status.json',dict(status='reviewing',completed=18,total=18,updated_at=time.time()))
    code=subprocess.run([sys.executable,str(REPO/'reports/scripts/review_round2_local_valves.py')]).returncode
    if code:raise RuntimeError('Local response review failed; results retained')
    write(OUT/'status.json',dict(status='complete_verified',completed=18,total=18,updated_at=time.time(),elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','worker']);p.add_argument('--index',type=int);a=p.parse_args()
    worker(a.index) if a.command=='worker' else globals()[a.command]()

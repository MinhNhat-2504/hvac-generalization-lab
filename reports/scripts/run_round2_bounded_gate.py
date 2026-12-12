"""Fixed-budget history-boundary ablations; lock before third-day states."""
import argparse
import json
import subprocess
import sys
import time
import numpy as np
from run_round2_reheat_cohort import REPO,ROOT,sha,write
from round2_local_valves import BRANCHES,REQUESTS,local_action
from round2_bounded_gate import fit_model

OUT=REPO/'experiments/round2/analysis/bounded_gate_20261204'
TRAIN=OUT.parent/'local_valve_response';OLD=OUT.parent/'grouped_reheat'
REFERENCE=OUT.parent/'response_gate_20261204'
WINDOWS=(('unoccupied',1296,1440),('arrival',1440,1458))
CASES=(('building_train_1','denver_7'),('building_train_2','fairbanks_2'),('building_train_4','phoenix_8'),('building_train_5','denver_3'),('building_train_7','fairbanks_7'),('building_train_8','phoenix_4'))

def window(index,headcount):return [n for n,start,stop in WINDOWS if start<=index<stop and (headcount==0 if n=='unoccupied' else headcount>0)]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);old=json.loads((TRAIN/'protocol.json').read_text());review=json.loads((TRAIN/'verified_review.json').read_text())
    assert review['status']=='complete_verified' and review['public_predictions_sha256']==sha(TRAIN/'public_local_predictions.npz')
    sources=('round2_bounded_gate.py','test_round2_bounded_gate.py','run_round2_bounded_gate.py','review_round2_bounded_gate.py','round2_response_gate.py','round2_local_valves.py','round2_grouped_reheat.py','run_round2_reheat_cohort.py','round2_reheat_ladder.py')
    plan=dict(cases=[c for b,w in CASES for c in old['cases'] if c['building']==b and c['weather']==w],seed=old['seed'],prefix_steps=1458,branch_steps=7,windows=WINDOWS,branches=BRANCHES,
        manifest_sha256=old['manifest_sha256'],policy_sha256=old['policy_sha256'],sources={n:sha(REPO/'reports/scripts'/n) for n in sources},
        training_review_sha256=sha(TRAIN/'verified_review.json'),training_predictions_sha256=sha(TRAIN/'public_local_predictions.npz'),old_model_sha256=sha(OLD/'verified_review.json'),
        reference_models_sha256=sha(REFERENCE/'models.json'),development_support_sha256=sha(OUT.parent/'response_gate_support_20261204/verified_review.json'),
        training='Six LOBO folds on SAME197 old unique doses, not the later52 development-test labels. Fixed public active label>1e-4K, available35min. Train-only18-feature normalization. Bound ONLY standardized5/30min trends to[-3,3] in training and query. Bounded logistic ablation fixed balanced L2=1. Primary nonlinear vote: nearest dose in each distinct training checkpoint, top3 checkpoints, weights exp(-RMSdistance^2/(2*.5^2)), fixed threshold.5. No hyperparameter search. Active-only amplitude copied bitwise from previous models in every variant; no amplitude refit.',
        primary='Primary=bounded nonlinear distinct-state vote. Comparators zero, old linear/saturation, previous unbounded logistic gate, bounded logistic gate and common ungated amplitude. Full ablations reported; never switch primary to best test variant. Equal-building MAE and checkpoint-balanced sensitivity; classification once per unique dose.',
        gate='Overall gated MAE <=.90*best comparator; <=1.05*best comparator for every available building/window/Phoenix; active recall and flat specificity >=.8; >=3 active and >=10 flat test doses across >=3 buildings and both windows. Missing class/support is insufficient, not passed.',
        test='Six cases across all six known buildings, climates assigned Denver/Fairbanks/Phoenix cyclically by ascending building number. First public-eligible state in next-day unoccupied[1296,1440) and arrival[1440,1458). No outcome selection or replacement. Same 11 local arms/native clipping/actual-command dedup, plant/RNG/sham/delivery audit. Prefix V12 unchanged. Models locked before collecting test labels.',
        scope='Additional unseen-by-fit state/action labels on exposed known buildings, not independent unseen-building confirmation. Offline counterfactual supervision is not deployed online identification. Physical telemetry only for integrity, never features or filtering. Background/control unchanged, no notebook export.')
    plan=json.loads(json.dumps(plan));p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:write(p,plan)
    print('RESPONSE_GATE_PROTOCOL_LOCKED',sha(p),flush=True)

def verify_plan(require_models=True):
    p=json.loads((OUT/'protocol.json').read_text())
    for n,d in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==d
    assert sha(ROOT/'manifest.json')==p['manifest_sha256'] and sha(ROOT/'policies/V12.py')==p['policy_sha256']
    assert sha(TRAIN/'verified_review.json')==p['training_review_sha256'] and sha(TRAIN/'public_local_predictions.npz')==p['training_predictions_sha256'] and sha(OLD/'verified_review.json')==p['old_model_sha256']
    assert sha(REFERENCE/'models.json')==p['reference_models_sha256'] and sha(OUT.parent/'response_gate_support_20261204/verified_review.json')==p['development_support_sha256']
    if require_models:
        lock=json.loads((OUT/'models_lock.json').read_text());assert lock['protocol_sha256']==sha(OUT/'protocol.json') and lock['models_sha256']==sha(OUT/'models.json')
    return p

def fit():
    p=verify_plan(False)
    if (OUT/'models_lock.json').exists():verify_plan();print('USING_FROZEN_MODELS');return
    assert not list(OUT.glob('building*.json')),'Do not fit after test collection'
    with np.load(TRAIN/'public_local_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);models={};reference=json.loads((REFERENCE/'models.json').read_text())['models']
    for case in p['cases']:
        b=case['building'];mask=a['building']!=b;models[b]=fit_model(a['x'][mask],a['y'][mask],ids[mask],states[mask],reference[b]['amplitude'])
    def convert(o):
        if isinstance(o,np.ndarray):return o.tolist()
        raise TypeError(type(o).__name__)
    (OUT/'models.json').write_text(json.dumps(dict(protocol_sha256=sha(OUT/'protocol.json'),models=models),default=convert,indent=2)+'\n',encoding='utf-8')
    write(OUT/'models_lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),models_sha256=sha(OUT/'models.json'),locked_before_test=True))
    print('SIX_RESPONSE_MODELS_LOCKED',sha(OUT/'models.json'),flush=True)

def worker(index):
    import run_round2_reheat_cohort as c
    c.OUT=OUT;c.BRANCHES=BRANCHES;c.WINDOWS=WINDOWS;c.candidate_window=window;c.ladder_action=local_action;c.verify_plan=verify_plan
    c.worker(index)
    item=verify_plan()['cases'][index];path=OUT/(item['building']+'__'+item['weather']+'.json');data=json.loads(path.read_text());assert len(data['public_prefix'])==1458
    data['steps']=1458;write(path,data)
    write(OUT/'current_worker.json',dict(status='complete',case=path.stem,prefix_steps=1458,states=len(data['states']),updated_at=time.time()))

def run():
    p=verify_plan();start=time.monotonic()
    for i,case in enumerate(p['cases']):
        key=case['building']+'__'+case['weather'];path=OUT/(key+'.json')
        if path.exists():assert json.loads(path.read_text())['protocol_sha256']==sha(OUT/'protocol.json');continue
        write(OUT/'status.json',dict(status='running',completed=i,total=6,case=key,updated_at=time.time()))
        with (OUT/(key+'.log')).open('a') as log:code=subprocess.run([sys.executable,'-u',__file__,'worker','--index',str(i)],stdout=log,stderr=subprocess.STDOUT).returncode
        if code:write(OUT/'status.json',dict(status='failed',completed=i,total=6,case=key));raise RuntimeError('Inspect worker log')
        print('RESPONSE_GATE_CASE_COMPLETE',i+1,'/6',key,flush=True)
    subprocess.run([sys.executable,str(REPO/'reports/scripts/review_round2_bounded_gate.py')],check=True)
    write(OUT/'status.json',dict(status='complete_verified',completed=6,total=6,elapsed_seconds=time.monotonic()-start,updated_at=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','fit','run','worker']);p.add_argument('--index',type=int);a=p.parse_args();worker(a.index) if a.command=='worker' else globals()[a.command]()

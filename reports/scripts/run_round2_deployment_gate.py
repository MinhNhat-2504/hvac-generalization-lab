"""Lock a deployable ensemble before generating a separate building cohort."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import csv
import inspect
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from run_round2_reheat_cohort import ROOT,REPO,sha,write,load_module

OUT=REPO/'experiments/round2/analysis/deployment_gate_20261204'
PARENT=OUT.parent/'bounded_gate_20261204'
PRIOR=OUT.parent/'response_gate_20261204'
SCENARIOS=Path('smart_buildings/holdout_deployment_gate_20261204')
SEED=2026120400
WEATHER=('denver_7','fairbanks_2','phoenix_8')
WINDOWS=(('unoccupied',1296,1440),('arrival',1440,1458))

def read(p):return json.loads(Path(p).read_text())

def window(i,people):
    return [n for n,start,stop in WINDOWS if start<=i<stop and (people==0 if n=='unoccupied' else people>0)]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():verify(False);return
    assert not (ROOT/SCENARIOS).exists(), 'Cohort already exists before lock'
    for seed in range(SEED,SEED+30):
        assert not list((ROOT/'smart_buildings').rglob(f'building_{seed}*')), 'Seed already materialized'
    parent=read(PARENT/'verified_review.json');assert parent['passed']
    source_names=['round2_deployment_gate.py','test_round2_deployment_gate.py',
        'run_round2_deployment_gate.py','review_round2_deployment_gate.py',
        'round2_bounded_gate.py','round2_response_gate.py','round2_grouped_reheat.py',
        'round2_local_valves.py','round2_reheat_ladder.py','run_round2_reheat_cohort.py']
    p=dict(seed_start=SEED,max_seed_attempts=30,building_count=3,weathers=WEATHER,
        prefix_steps=1458,branch_steps=7,seed=20261202,windows=WINDOWS,
        sources={n:sha(REPO/'reports/scripts'/n) for n in source_names},
        holdout_generator_sha256=sha(REPO/'hvaclab/holdout.py'),
        manifest_sha256=sha(ROOT/'manifest.json'),policy_sha256=sha(ROOT/'policies/V12.py'),
        parent_review_sha256=sha(PARENT/'verified_review.json'),
        parent_models_sha256=sha(PARENT/'models.json'),prior_models_sha256=sha(PRIOR/'models.json'),
        deployment='No fitting. Copy all six locked LOBO members. Mean of six nonlinear votes; gate at0.5 then multiply arithmetic mean of six unchanged amplitudes. Same mean-amplitude with mean prior-logistic/bounded-logistic votes for comparators. No building ID, member selection, calibration, online fitting or hyperparameter search.',
        generation='First3structurallyvalid seeds from2026120400..2026120429, official patched generator via frozen holdout helper, shipped-range footprint correction and28..85zones. Structural rejections/rescaling logged before any rollout. All3known weather strips crossed with all3buildings. No reward/response selection or replacement.',
        collection='New scenario root only. Independent V12 reference replay1458steps before each branch replay, same reset seed and full scalar equality. Earliest public-eligible VAV in each fixed unoccupied/arrival window; missing windows retained. Same11local signed valve arms, actual-command dedup, identical plant/RNG and unchanged other actions. No private features.',
        gate='Fixed primary must improve equal-building MAE>=10% over best of zero/ungated/prior-logistic/bounded-logistic; <=5%regression perbuilding/window/Phoenix; recall and specificity>=0.8; >=3active and>=10flat unique doses,>=3supportedbuildings,bothwindows. ADDITIONAL transfer coverage: active responses at>=3distinct checkpoints across>=2newbuildings. Missing support=insufficient, not success. No confidence intervals from correlated doses.',
        scope='First separately generated Round2 building cohort for this forecast ensemble, under locally recorded exposure audit. Known weather/stations, conditioned on structural validity and public actuator eligibility. Offline counterfactual supervision remains; no absolute-temperature/background/controller/Kaggle qualification or notebook export.')
    write(OUT/'protocol.json',p)
    members=read(PARENT/'models.json')['models'];prior=read(PRIOR/'models.json')['models']
    write(OUT/'model.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
        members=[dict(bounded=members[k],reference=prior[k]) for k in sorted(members)]))
    write(OUT/'model_lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'model.json'),locked_before_generation=True))
    print('DEPLOYMENT_ENSEMBLE_LOCKED',sha(OUT/'model.json'),flush=True)

def verify(cohort=True):
    p=read(OUT/'protocol.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    assert sha(REPO/'hvaclab/holdout.py')==p['holdout_generator_sha256']
    for path,key in ((ROOT/'manifest.json','manifest_sha256'),(ROOT/'policies/V12.py','policy_sha256'),
        (PARENT/'verified_review.json','parent_review_sha256'),(PARENT/'models.json','parent_models_sha256'),(PRIOR/'models.json','prior_models_sha256')):assert sha(path)==p[key]
    lock=read(OUT/'model_lock.json');assert lock['model_sha256']==sha(OUT/'model.json') and lock['protocol_sha256']==sha(OUT/'protocol.json')
    if cohort:
        c=read(OUT/'cohort.json');assert c['protocol_sha256']==sha(OUT/'protocol.json')
        for n,h in c['files'].items():assert sha(ROOT/n)==h
        return dict(p,cases=c['cases'])
    return p

def generate():
    p=verify(False)
    if (OUT/'cohort.json').exists():verify();return
    assert not (OUT/'generation_started.json').exists(), 'Inspect partial generation; never overwrite'
    target=(ROOT/SCENARIOS).resolve();assert target.is_relative_to((ROOT/'smart_buildings').resolve()) and not target.exists()
    for s in range(SEED,SEED+30):assert not (ROOT/'smart_buildings/buildings'/f'building_{s}.yaml').exists()
    write(OUT/'generation_started.json',dict(protocol_sha256=sha(OUT/'protocol.json')))
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    helper=load_module('fresh_gate_holdout_helper',REPO/'hvaclab/holdout.py')
    buildings=helper.build_valid_set(SEED,3,list(WEATHER),SCENARIOS,max_attempts=30)
    assert len(buildings)==3, 'Insufficient structural cohort; preserve generation logs'
    cases=[];files={}
    for b in buildings:
        for w in WEATHER:
            folder=ROOT/SCENARIOS/b/w
            for f in folder.rglob('*'):
                if f.is_file():files[f.relative_to(ROOT).as_posix()]=sha(f)
            cases.append(dict(building=b,weather=w,config_sha256=sha(folder/'config.gin')))
        f=ROOT/'smart_buildings/buildings'/(b+'.yaml');files[f.relative_to(ROOT).as_posix()]=sha(f)
    write(OUT/'cohort.json',dict(protocol_sha256=sha(OUT/'protocol.json'),buildings=buildings,cases=cases,files=files))
    print('NINE_FRESH_BUILDING_CASES_LOCKED',buildings,flush=True)

def baseline(index):
    import numpy as np
    from numba import njit
    p=verify();case=p['cases'][index];key=case['building']+'__'+case['weather']
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    from smart_buildings import evaluate as ev
    load_module('fresh_gate_manifest',ROOT/'run_round2_baselines.py').check(ROOT)
    @njit
    def seed(n):np.random.seed(n)
    random.seed(p['seed']);np.random.seed(p['seed']);seed(p['seed'])
    folder=ROOT/SCENARIOS/case['building']/case['weather'];env=ev.load_hybrid_environment(folder/'config.gin')
    meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    policy=load_module('fresh_gate_V12',ROOT/'policies/V12.py').FinalPolicy(meta,spec)
    obs,_=env.reset();rows=[]
    for i in range(p['prefix_steps']):
        action=policy.get_action(obs);validated=ev.validate_action(action,spec)
        assert all(np.array_equal(action[n],validated[n]) for n in action)
        obs,reward,end,trunc,_=env.step(validated);assert not(end or trunc)
        info,r=env.get_reward_info_and_response()
        rows.append([float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),-.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),.2*float(r.normalized_carbon_emission),float(r.total_occupancy)])
        if (i+1)%288==0:print('FRESH_REFERENCE',key,i+1,flush=True)
    path=ROOT/'results/training'/(key+'__V12.csv');path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists(), 'Never overwrite reference'
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(('epoch','reward','comfort','energy','carbon','occupancy'));writer.writerows(rows)
    write(OUT/(key+'.reference.json'),dict(protocol_sha256=sha(OUT/'protocol.json'),scalar_sha256=sha(path),steps=len(rows)))

def worker(index):
    import run_round2_reheat_cohort as c
    from round2_local_valves import BRANCHES,local_action
    p=verify();item=p['cases'][index];key=item['building']+'__'+item['weather']
    ref=read(OUT/(key+'.reference.json'));scalar=ROOT/'results/training'/(key+'__V12.csv')
    assert ref['protocol_sha256']==sha(OUT/'protocol.json') and ref['scalar_sha256']==sha(scalar)
    item['scalar_sha256']=sha(scalar)
    c.OUT=OUT;c.BRANCHES=BRANCHES;c.WINDOWS=WINDOWS;c.candidate_window=window;c.ladder_action=local_action;c.verify_plan=lambda:p
    # Only scenario location changes in this audited collector; no simulator edits.
    source=inspect.getsource(c.worker);old="ROOT/'smart_buildings/training_scenarios'"
    assert source.count(old)==1
    exec(compile(source.replace(old,"ROOT/"+repr(SCENARIOS.as_posix())),str(Path(__file__)), 'exec'),c.__dict__)
    c.worker(index)
    path=OUT/(key+'.json');d=read(path);assert len(d['public_prefix'])==1458
    d['steps']=1458;write(path,d)

def run():
    p=verify();start=time.monotonic()
    for i,item in enumerate(p['cases']):
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
        if path.exists():assert read(path)['protocol_sha256']==sha(OUT/'protocol.json');continue
        write(OUT/'status.json',dict(status='running',completed=i,total=9,case=key,updated_at=time.time()))
        with (OUT/(key+'.log')).open('a') as log:
            for command in ('baseline','worker'):
                if command=='baseline' and (OUT/(key+'.reference.json')).exists():continue
                subprocess.run([sys.executable,'-u',__file__,command,'--index',str(i)],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('FRESH_GATE_CASE_COMPLETE',i+1,'/9',key,flush=True)
    subprocess.run([sys.executable,str(REPO/'reports/scripts/review_round2_deployment_gate.py')],check=True)
    write(OUT/'status.json',dict(status='complete_verified',completed=9,total=9,elapsed_seconds=time.monotonic()-start,updated_at=time.time()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','generate','baseline','worker','run']);parser.add_argument('--index',type=int);args=parser.parse_args()
    try:
        globals()[args.command](args.index) if args.command in ('baseline','worker') else globals()[args.command]()
    except Exception as error:
        write(OUT/'error.json',dict(command=args.command,index=args.index,error=repr(error),updated_at=time.time()));raise

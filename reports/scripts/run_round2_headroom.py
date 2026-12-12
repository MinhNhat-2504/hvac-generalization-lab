"""Frozen public-headroom envelope on new buildings, original V12 branches."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import run_round2_structural_transfer as base
from round2_public_headroom import envelope
from round2_local_valves import public_features

REPO=base.REPO;ROOT=base.ROOT;sha=base.sha;read=base.read
OUT=REPO/'experiments/round2/analysis/headroom_transfer_20261205_v2'
DEV=OUT.parent/'public_headroom_20261205';PARENT=base.OUT
SCENARIOS=Path('smart_buildings/holdout_headroom_transfer_20261205')
SEED=2026120550
ORIGINAL_ARMS=base.receipt_arms

def write(path,data):
    if Path(path).name.endswith('.receipt.json'):data=dict(data,target=int(data['target']))
    temp=Path(path).with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():verify(False);return
    base.verify();assert not (ROOT/SCENARIOS).exists()
    for s in range(SEED,SEED+30):assert not list((ROOT/'smart_buildings').rglob(f'building_{s}*'))
    parent=read(PARENT/'protocol.json');dev=read(DEV/'model_lock.json')
    assert dev['model_sha256']==sha(DEV/'model.json') and dev['locked_before_fresh_generation']
    sources=list(parent['sources'])+['round2_public_headroom.py','test_round2_public_headroom.py','test_round2_headroom_receipt.py','develop_round2_headroom.py','run_round2_headroom.py','review_round2_headroom.py','audit_round2_headroom.py','supervise_round2_headroom.py','report_round2_headroom.py']
    p=dict(parent,sources={n:sha(REPO/'reports/scripts'/n) for n in sources},seed_start=SEED,
           parent_protocol_sha256=sha(PARENT/'protocol.json'),parent_review_sha256=sha(PARENT/'verified_review.json'),
           model_sha256=sha(DEV/'model.json'),development_lock_sha256=sha(DEV/'model_lock.json'),
           development_audit_sha256=sha(DEV/'independent_audit.json'),
           primary='FROZEN empirical public-headroom set-valued envelope. One max-calibration radius; no refit in fresh cases. Decision -1 is abstention, never flat. Proxy units NOTW/K, empirical NOTprobability/confidence guarantee.',
           generation='First3structurallyvalidNEWseeds2026120550..579 crossedwithsame3knownweather; retain missing/failedcases. Verifyfloormaphashdisjointfrom12exposeddevelopmentbuildings. PredictionlockBEFOREgeneration.',
           gates='Coverage all3buildings/bothwindows;>=3activecheckpoints/2buildings,>=10flatdoses. Overallsetcoverage>=.95,decisivecoverage>=.6,selectiveaccuracy>=.95,activeANDflatdecisiverecall>=.7. Eachavailablebuilding/window/Phoenix setcoverage>=.95 anddecisivecoverage>=.4. Abstentionsremaininclasscoverage denominator; allgroupcountsreported. Failure/insufficientretained; noalternativechosen.',
           scope='New-building structural uncertainty diagnostic; known weather. PriorLOBOweaknessdisclosed. No claimconformalcoverage,watts/Kresponse,comfort,Kagglegain orV13. NativeV12unchanged; no gain/controllerexport.',created_at=time.time())
    write(OUT/'protocol.json',p);write(OUT/'model.json',read(DEV/'model.json'));write(OUT/'comparator.json',read(PARENT/'comparator.json'))
    write(OUT/'prediction_lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'model.json'),comparator_sha256=sha(OUT/'comparator.json'),locked_before_generation=True,created_at=time.time()))
    print('FRESH_HEADROOM_LOCKED',sha(OUT/'protocol.json'),flush=True)

def verify(cohort=True):
    p=read(OUT/'protocol.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    assert sha(PARENT/'protocol.json')==p['parent_protocol_sha256'] and sha(PARENT/'verified_review.json')==p['parent_review_sha256']
    assert sha(DEV/'model_lock.json')==p['development_lock_sha256'] and sha(DEV/'model.json')==sha(OUT/'model.json')==p['model_sha256']
    assert sha(DEV/'independent_audit.json')==p['development_audit_sha256']
    assert read(OUT/'comparator.json')==read(PARENT/'comparator.json')
    for name,key in [('manifest.json','manifest_sha256'),('policies/V12.py','policy_sha256')]:assert sha(ROOT/name)==p[key]
    assert sha(REPO/'hvaclab/holdout.py')==p['holdout_generator_sha256']
    lock=read(OUT/'prediction_lock.json');assert lock['protocol_sha256']==sha(OUT/'protocol.json') and lock['model_sha256']==sha(OUT/'model.json') and lock['comparator_sha256']==sha(OUT/'comparator.json')
    if cohort:
        c=read(OUT/'cohort.json');assert c['protocol_sha256']==sha(OUT/'protocol.json')
        for n,h in c['files'].items():assert sha(ROOT/n)==h
        return dict(p,cases=c['cases'])
    return p

def receipt_arms(state,prefix,action,valve,bundle):
    arms=ORIGINAL_ARMS(state,prefix,action,valve,bundle);model=read(OUT/'model.json')
    for arm in arms:arm['public_headroom']=envelope(public_features(state,prefix,arm)[0],model['radius']);arm['headroom_model_sha256']=sha(OUT/'model.json')
    return arms

def configure():
    base.OUT=OUT;base.SCENARIOS=SCENARIOS;base.SEED=SEED;base.verify=verify;base.write=write;base.receipt_arms=receipt_arms;base.__file__=__file__

def generate():
    configure();base.generate();c=read(OUT/'cohort.json');model=read(OUT/'model.json')
    exposed=model['training_buildings'];new=c['buildings'];assert not set(new)&set(exposed)
    oldhash={sha(ROOT/'smart_buildings/buildings'/(b+'.yaml')) for b in exposed}
    hashes={b:sha(ROOT/'smart_buildings/buildings'/(b+'.yaml')) for b in new};assert not oldhash&set(hashes.values())
    write(OUT/'initial_cohort_audit.json',dict(status='complete_verified',building_hashes=hashes,development_buildings=exposed,cohort_sha256=sha(OUT/'cohort.json'),prediction_lock_sha256=sha(OUT/'prediction_lock.json'),zero_case_outputs=not any((OUT/(x['building']+'__'+x['weather']+'.json')).exists() for x in c['cases'])))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','generate','baseline','worker','case']);p.add_argument('--index',type=int);a=p.parse_args()
    if a.command=='prepare':prepare();return
    configure()
    if a.command=='generate':generate()
    else:getattr(base,a.command)(a.index)

if __name__=='__main__':
    try:main()
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True);write(OUT/'error.json',dict(error=repr(error),updated_at=time.time()));raise

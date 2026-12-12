"""Fresh structural-response confirmation, locked before generation and labels."""
import argparse
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import run_round2_deployment_gate as old
from round2_structural_response import predict
from round2_local_valves import BRANCHES,local_action,public_features

REPO=old.REPO;ROOT=old.ROOT;sha=old.sha;read=old.read;write=old.write
COMPARATOR=old.OUT/'model.json'
OUT=REPO/'experiments/round2/analysis/structural_transfer_20261204'
DESIGN=OUT.parent/'response_design_review_20261204_v2'
SCENARIOS=Path('smart_buildings/holdout_structural_transfer_20261204')
SEED=2026120450;WEATHER=('denver_7','fairbanks_2','phoenix_8');WINDOWS=(('unoccupied',1296,1440),('arrival',1440,1458))

def window(i,people):return [n for n,lo,hi in WINDOWS if lo<=i<hi and (people==0 if n=='unoccupied' else people>0)]

def receipt_arms(state,prefix,action,valve,bundle):
    arms=[]
    for name in BRANCHES:
        command,fraction,delta=local_action(action,valve,name);x=public_features(state,prefix,dict(valve_fraction=fraction));pred,contrast,score=predict(bundle,x[:1])
        arms.append(dict(name=name,valve_fraction=fraction,delta_fraction=delta,action={n:v.tolist() for n,v in command.items()},public_x=x.tolist(),predicted_active={n:bool(v[0]) for n,v in pred.items()},proxy_contrast=float(contrast[0]),frozen_score=float(score[0])))
    return arms

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():verify(False);return
    candidate=read(DESIGN/'candidate_lock.json');assert candidate['bank_index']==10 and candidate['alpha']==.1 and candidate['cap_K']==308.15 and candidate['selection_after_examined_labels']
    assert not (ROOT/SCENARIOS).exists()
    for seed in range(SEED,SEED+30):assert not list((ROOT/'smart_buildings').rglob(f'building_{seed}*')),'Seed already exposed/materialized'
    sources=('round2_structural_response.py','test_round2_structural_transfer.py','run_round2_structural_transfer.py','review_round2_structural_transfer.py','audit_round2_structural_transfer.py','report_round2_structural_transfer.py','supervise_round2_structural_transfer.py','run_round2_deployment_gate.py','review_round2_deployment_gate.py','run_round2_reheat_cohort.py','round2_local_valves.py','round2_reheat_ladder.py','round2_bounded_gate.py','round2_response_gate.py','round2_grouped_reheat.py')
    p=dict(status='fresh_structural_confirmation_protocol',sources={n:sha(REPO/'reports/scripts'/n) for n in sources},candidate_sha256=sha(DESIGN/'candidate_lock.json'),design_review_sha256=sha(DESIGN/'verified_review.json'),
        frozen_comparator_sha256=sha(COMPARATOR),holdout_generator_sha256=sha(REPO/'hvaclab/holdout.py'),manifest_sha256=sha(ROOT/'manifest.json'),policy_sha256=sha(ROOT/'policies/V12.py'),
        seed_start=SEED,max_seed_attempts=30,building_count=3,weathers=list(WEATHER),prefix_steps=1458,branch_steps=7,seed=20261202,windows=WINDOWS,
        primary='EXACTexisting alpha.1/cap308.15publicheatproxy finitecandidate-minusreference; active iff abscontrast>1e-12 inproxyunits. Selectedonold307examinedlabels, nowfrozen. No amplitude/gain fitting, newshape, calibratedprobability or alternative-memberselection.',
        comparators='Alwaysflatzero, unclippedlinearpublicheatproxy(nonzero>1e-12), existing6memberfrozennearestmeanvote>=.5 from earlierdeploymentmodel. No refit/reweight/buildingID or amplitude comparison.',
        generation='First3structurallyvalid previouslyunmaterialized seeds2026120450..479, frozenpatchedholdouthelper, shippedrangefootprint correction and28..85zones. All3KNOWNweatherstrips crossedwithall3NEWbuildings. Structuralreject/rescale logs precedeoutcomes. Neverreplaceeligible/missing/failedcases basedonresponse/reward.',
        collection='Independent1458stepV12reference percase, thenexactnative/actionshadowbranchreplay. Earliest publiceligibleVAVin eachfixedwindow, missingwindowsretained.11local signedarms(reference/sham/zeroalias,+/-.01/.025/.05/.10), actualcommanddedup notoutcomededup. Sameplant/RNG, onlytargetvalvechanges. Privatefirst-step flow/SAT/water/valvedelivery audit only, NEVERpredictioninputs.',
        prediction_receipt='Immediatelyafterpubliceligibility andBEFOREanyclonedbranchstep, persistall11candidatepublicfeatures, fullcommands, fixedprimary/comparatoroutputs/proxycontrast underoneperstate receipt. Source-adapt frozenworker onlyfornewscenariopath, prebranchreceipthook and1458finalmetadata. Auditcommands/features/outputs againstreceipt afterlabels.',
        labels='PRIMARYuniqueactualnonzerodoses: maxabsPUBLICreceivedcontrast atalignedphysical5..30min>1e-4K. SixdependenthorizonrowsNOTindependentreplicates. Secondary5min/30min active labels reported, no thresholdretuning. No physicaltemperature/coil label selects model.',
        gates='Primaryoverallrecall>=.8 andspecificity>=.8;atleast3activecheckpointsacross2newbuildings,>=10flatdoses,all3newbuildingshavepublicsupport,bothwindowsrepresented. Everybuilding/bothwindows/Phoenix recall/spec>=.8 whenclasspresent; absentrate isN/A. Compareprimaryoverallrecall/spec tofrozennearest with<=.05absolute regression permitted. Missingglobalclass/support=insufficientnotpass. Allcrossgroups/directions/horizons andcountsreported;noCIs fromdependentdoses.',
        resources='OneCPUworker;Windows supervisor admitsnextcase onlywith>=1.25GiBglobalavailableRAM; preserves checkpoints/logs/reference/receipts. No parallelrollouts. Nativeupperbound26244steps+<=1386branchsteps. NoGPU requirement.',
        scope='GenuineNEWbuilding/freshstate structuralhypothesisconfirmation onKNOWNweather, after307dosedesignselection. Notunseenclimate, amplitude, absoluteforecast, onlineidentification, closedloopcomfort/energy/Kagglequalification orV13. Structuralpassauthorizesonlyseparatefutureamplitudedesign; noautomaticmodel/notebookexport.')
    write(OUT/'protocol.json',p)
    # Exact frozen comparator copy; no training.
    write(OUT/'comparator.json',read(COMPARATOR))
    write(OUT/'prediction_lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),comparator_sha256=sha(OUT/'comparator.json'),candidate_sha256=p['candidate_sha256'],locked_before_generation=True))
    print('STRUCTURAL_HYPOTHESIS_LOCKED',sha(OUT/'protocol.json'),flush=True)

def verify(cohort=True):
    p=read(OUT/'protocol.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for path,key in ((DESIGN/'candidate_lock.json','candidate_sha256'),(DESIGN/'verified_review.json','design_review_sha256'),(COMPARATOR,'frozen_comparator_sha256'),(REPO/'hvaclab/holdout.py','holdout_generator_sha256'),(ROOT/'manifest.json','manifest_sha256'),(ROOT/'policies/V12.py','policy_sha256')):assert sha(path)==p[key]
    lock=read(OUT/'prediction_lock.json');assert lock['protocol_sha256']==sha(OUT/'protocol.json') and lock['comparator_sha256']==sha(OUT/'comparator.json') and lock['locked_before_generation']
    assert read(OUT/'comparator.json')==read(COMPARATOR),'Frozencomparatorcopydiffers'
    if cohort:
        c=read(OUT/'cohort.json');assert c['protocol_sha256']==sha(OUT/'protocol.json')
        for n,h in c['files'].items():assert sha(ROOT/n)==h
        return dict(p,cases=c['cases'])
    return p

def generate():
    # Existing generator recipe, parameterized in memory; old source untouched.
    saved={n:getattr(old,n) for n in ('OUT','SCENARIOS','SEED','WEATHER','verify')}
    try:
        old.OUT=OUT;old.SCENARIOS=SCENARIOS;old.SEED=SEED;old.WEATHER=WEATHER;old.verify=verify;old.generate()
    finally:
        for n,v in saved.items():setattr(old,n,v)

def baseline(index):
    # Native1458stepV12reference implementation unchanged.
    saved={n:getattr(old,n) for n in ('OUT','SCENARIOS','verify')}
    try:old.OUT=OUT;old.SCENARIOS=SCENARIOS;old.verify=verify;old.baseline(index)
    finally:
        for n,v in saved.items():setattr(old,n,v)

def worker(index):
    import run_round2_reheat_cohort as c
    p=verify();item=p['cases'][index];key=item['building']+'__'+item['weather'];ref=read(OUT/(key+'.reference.json'));scalar=ROOT/'results/training'/(key+'__V12.csv')
    assert ref['protocol_sha256']==sha(OUT/'protocol.json') and ref['scalar_sha256']==sha(scalar);item['scalar_sha256']=sha(scalar)
    bundle=read(OUT/'comparator.json');recorded=set()
    def receipt(i,windows,target,vav,raw,temperature,action,valve,people,mode,prefix):
        if not windows:return
        window_name=windows[0]
        if window_name in recorded:return
        state=dict(index=i,target=target,public_origin=dict(received_temperature_K=temperature.tolist(),raw_flow_valve_supply_water_pressure=raw.tolist(),headcount=float(people),comfort_mode=int(mode)))
        arms=receipt_arms(state,prefix,action,valve,bundle)
        value=dict(status='frozen_prediction_before_branches',protocol_sha256=sha(OUT/'protocol.json'),prediction_lock_sha256=sha(OUT/'prediction_lock.json'),case=key,index=i,target=target,vav=vav,window=window_name,arms=arms)
        path=OUT/(key+f'@{i}.receipt.json')
        if path.exists():assert read(path)==value,'Existingprelabelreceipt differs'
        else:write(path,value)
        recorded.add(window_name);print('PREBRANCH_PREDICTIONS_LOCKED',key,i,flush=True)
    c.OUT=OUT;c.BRANCHES=BRANCHES;c.WINDOWS=WINDOWS;c.candidate_window=window;c.ladder_action=local_action;c.verify_plan=lambda:p;c.record_structural_origin=receipt
    source=inspect.getsource(c.worker);oldpath="ROOT/'smart_buildings/training_scenarios'";assert source.count(oldpath)==1;source=source.replace(oldpath,'ROOT/'+repr(SCENARIOS.as_posix()))
    point="target=select_region(raw,bool(action['discrete_action'][policy.water_discrete_idx]),vavs) if available else None";assert source.count(point)==1
    hook="\n            if target is not None: record_structural_origin(i,[w for w in available if w not in selected],target,vavs[target],raw,temperature,action,extract.zones[target][2]['reheat_valve_percentage_command'],context['occupants'],float(obs[policy.comfort_now_idx])>.5,prefix)"
    source=source.replace(point,point+hook);exec(compile(source,str(Path(__file__)),'exec'),c.__dict__);c.worker(index)
    path=OUT/(key+'.json');d=read(path);assert len(d['public_prefix'])==p['prefix_steps'];d['steps']=p['prefix_steps'];write(path,d)

def case(index):
    p=verify();item=p['cases'][index];key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
    if path.exists():assert read(path)['protocol_sha256']==sha(OUT/'protocol.json');return
    with (OUT/(key+'.log')).open('a') as log:
        for stage in ('baseline','worker'):
            if stage=='baseline' and (OUT/(key+'.reference.json')).exists():continue
            subprocess.run([sys.executable,'-u',__file__,stage,'--index',str(index)],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('STRUCTURAL_CASE_COMPLETE',index+1,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','generate','baseline','worker','case']);parser.add_argument('--index',type=int);a=parser.parse_args()
    try:globals()[a.command](a.index) if a.command in ('baseline','worker','case') else globals()[a.command]()
    except Exception as error:write(OUT/'error.json',dict(command=a.command,index=a.index,error=repr(error),updated_at=time.time()));raise

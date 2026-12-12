"""Fixed 2x2 on/off-estimator and response-head ablation; unchanged V12 replay."""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import numpy as np
import run_round2_schedule_forcing as original
from run_round2_room_dynamics import REPO,CASES,sha,write

OLD=original.OUT
OUT=REPO/'experiments/round2/analysis/directional_heads'
NAMES=('shared_coupled','directional_coupled','shared_separated','directional_separated')


def plan():
    return dict(cases=CASES,steps=882,seed=20261202,models=NAMES,primary='directional_separated',
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_directional_heads.py','test_round2_directional_heads.py','run_round2_directional_heads.py','review_round2_directional_heads.py')},
        old_protocol_sha256=sha(OLD/'protocol.json'),old_review_sha256=sha(OLD/'verified_review.json'),
        old_inputs={('__'.join(c)):{'json':sha(OLD/('__'.join(c)+'.json')),'arrays':sha(OLD/('__'.join(c)+'.npz'))} for c in CASES},
        hypothesis='One fixed2x2, no search. SharedoldScheduleForcing remains exactcontrol; independent nonnegative on/off RLS estimators use same delayed labels,ridge.1,forget.999,zeroinitial. Offlabel cannot updateoncoefficient. Originalfourinputgain learner unchanged.',
        head='Separated forecast=learnedbackground under explicitly supplied referencecommand + oldanchor(candidate)-oldanchor(reference). Primary directional+separated. Original response retained by construction, not a new identification/accuracy improvement. Currentstate reference=candidate=previouscommand.',
        checks='Alloldscalar,forecast,gain checks retained and old sharedarrays/checkpoints/paths bitwise exact. All4arms finite and samecausal observations. Headresponse differences matcholdanchor within3e-12K. No controllerchanges, privateinput or trueheatcoefficients; no newplantbranch.',
        gates='Primary overall/occupied/arrivalMAE >=5%better bestprior includinglatestSchedule; <=1%percaseoverall/<=5%percasearrival. At865 retain>=25%gain vsoriginalpre-schedulebest AND <=5%regression vslatestshared in eachcase. Endpoint>=5%better bestprior inclSchedule,<=5%percase. Pooled and separatelySAT/pressure effectMAE<=1%regression vsanchor; additive1e-12 numerical tolerance. No gate override or automatic control/notebook.',
        scope='Four repeatedlyexposed prefixes/twobuildings, reused12heldactiontargets. Fixedarchitecture screen, not independent generalization or comfortloss improvement.')


def worker(index):
    import round2_schedule_forcing as module
    from round2_directional_heads import DirectionalHeads
    key='__'.join(CASES[index]);replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    if not (replay/'protocol.json').exists():shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    box=dict(index=-1,points=[],paths=[],on=[],off=[],events=[])
    class Instrumented(DirectionalHeads):
        def observe(self,t):
            box['index']+=1;super().observe(t)
        def forecast(self,extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode,enabled=True):
            old=super().forecast(extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode,enabled)
            if horizon==7 and 'reference' not in box:box['reference']=copy.deepcopy(candidate)
            if enabled:
                reference=previous if horizon==1 else box['reference']
                directional=self.directional_forecast(extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode)
                shared_sep=self.separated_forecast(extractor,context,t,b,previous,reference,candidate,horizon,age_mode,current_mode,False)
                directional_sep=self.separated_forecast(extractor,context,t,b,previous,reference,candidate,horizon,age_mode,current_mode)
                if horizon==1:
                    if not np.array_equal(shared_sep,old) or not np.array_equal(directional_sep,directional):raise ValueError('Reference-only head changes background')
                    box['points'].append(np.stack([old[0],directional[0],shared_sep[0],directional_sep[0]]))
                    box['on'].append(self.directional_coefficient['on'].copy());box['off'].append(self.directional_coefficient['off'].copy())
                    box['events'].append([self.directional_events['on'],self.directional_events['off']])
                    if box['index']==865:box['checkpoint']=dict(events=dict(self.directional_events),on=self.directional_coefficient['on'].tolist(),off=self.directional_coefficient['off'].tolist())
                elif horizon==7:box['paths'].append(np.stack([old[1:],directional[1:],shared_sep[1:],directional_sep[1:]]))
                else:raise ValueError('Unexpected horizon')
            return old
    symbol=module.ScheduleForcing;module.ScheduleForcing=Instrumented;oldout=original.OUT;original.OUT=replay
    try:original.worker(index)
    finally:module.ScheduleForcing=symbol;original.OUT=oldout
    before=json.loads((OLD/(key+'.json')).read_text());after=json.loads((replay/(key+'.json')).read_text())
    for name in ('branches','checkpoint','exact_scalar_steps','exact_old_prediction_frames','inherited_gain_exact'):
        if before[name]!=after[name]:raise ValueError('New arm changed paired control: '+name)
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as a,np.load(replay/(key+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Shared control arrays changed')
        if len(box['points'])!=881 or not np.array_equal(np.array(box['points'])[:,0],a['predictions']):raise ValueError('Primary coverage/control differs')
    if len(box['paths'])!=3:raise ValueError('Missing branch paths')
    arrays=OUT/(key+'.npz');np.savez_compressed(arrays,index=np.arange(1,882),predictions=np.array(box['points']),on=np.array(box['on']),off=np.array(box['off']),events=np.array(box['events']))
    write(arrays.with_suffix('.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrays),
        old_control_exact=True,exact_scalar_steps=882,models=NAMES,checkpoint=box['checkpoint'],paths=[p.tolist() for p in box['paths']]))
    print('DIRECTIONAL_HEADS_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked heads experiment changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            d=json.loads(p.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Stale heads output')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Directional heads failed: '+key)
    print('ALL_DIRECTIONAL_HEADS_COMPLETE',flush=True)


if __name__=='__main__':main()

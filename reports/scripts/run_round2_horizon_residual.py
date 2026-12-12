"""Fixed delayed horizon-curve test with stable aligned baseline and old response."""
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
ALIGN=REPO/'experiments/round2/analysis/channel_alignment'
DIRECTIONAL=REPO/'experiments/round2/analysis/directional_heads'
OUT=REPO/'experiments/round2/analysis/horizon_residual'
NAMES=('aligned_baseline','age_only','horizon_curve')


def plan():
    return dict(cases=CASES,steps=882,seed=20261202,models=NAMES,primary='horizon_curve',
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_horizon_residual.py','test_round2_horizon_residual.py','run_round2_horizon_residual.py','review_round2_horizon_residual.py','round2_channel_alignment.py')},
        old_protocol_sha256=sha(OLD/'protocol.json'),directional_review_sha256=sha(DIRECTIONAL/'verified_review.json'),
        old_inputs={('__'.join(c)):{'shared':sha(OLD/('__'.join(c)+'.json')),'shared_arrays':sha(OLD/('__'.join(c)+'.npz')),'aligned_arrays':sha(ALIGN/('__'.join(c)+'.npz')),'directional':sha(DIRECTIONAL/('__'.join(c)+'.json')),'directional_arrays':sha(DIRECTIONAL/('__'.join(c)+'.npz'))} for c in CASES},
        model='One fixed residual table:direction(on/off)xeventage0..6xhorizon1..7xVAV. Signed eventRLSridge.1,forget.999,zeroinit,no positivity/decay/search. Unknown cells0. Stableperiods use oldaligned one-step readout; oldgain learner unchanged.',
        labels='For each public event-aligned origin, freeze inheritedgain,anchoredforcing,publicOAT/water/capacity/occupancy contexts. Propagate baseline with pastaligned context first, origincurrent held thereafter. As ACTUAL previouscommands become known, advance frozenbaseline; labelh only when receivedT atorigin+h arrives. Fit actualreceivedT minus frozenbaseline with realisedcommands. Future weather/occupancy never inputs; intervening modechange drops incompatible pendingorigins. Agewindow fixed0..6; reset percase.',
        forecast='Direct horizon-specific residual added once to referencebackground output, never repeated as perstepforcing. Candidate effect=oldanchor(candidate)-oldanchor(reference), preservedseparately. Labelsteps1..7 correspond currentstate thenphysical5..30min because roomTisaged. Ablations baseline/noresidual and age-onlyresidual heldasoutputoffset; primaryfullcurve fixedbeforeoutcomes.',
        checks='Oldscalar/prediction/checkpoint/branch/gain checks allretained and sharedoutputsexact. Newbaseline pointpredictions exactlymatch prioralignedreadout. Recompute RLS fromrawlabel log,validate origin+h=labelindex,publiceventdirection/age,checkpointbeforecurrentlabels,alloutputsfinite,algebraicresponsewithin3e-12.',
        gates='Primaryoverall/occupied/arrival>=5%betterbestprior includinglatest2x2; percaseoverall<=1%,arrival<=5%. Retain865>=25%gain vs originalpre-schedule AND <=5%regressionvsbestrecent shared/directional percase. Endpoint>=5%betterbestprior incllatest2x2,percase<=5%; pooled/SAT/pressure effect<=1%regressionvsanchor +1e-12numeric. No automaticcontrol/notebook.',
        scope='Fourexposed prefixes/twobuildings,2prioronsets perdirection atcheckpoint. Residualcurves include modelmismatch,unobserveddisturbances and command-model error; not physicalimpulseresponse identification or independenttransfer.')


def worker(index):
    import round2_schedule_forcing as module
    from round2_horizon_residual import HorizonResidual
    from round2_channel_alignment import ChannelHistory
    from round2_room_dynamics import PublicRoomFeatures
    key='__'.join(CASES[index]);replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    if not (replay/'protocol.json').exists():shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    box=dict(index=-1,points=[],paths=[],tags=[]);history=ChannelHistory();oldcontext=PublicRoomFeatures.context
    def context(self,obs):
        value=oldcontext(self,obs);box['past']=history.receive(value);return value
    class Instrumented(module.ScheduleForcing):
        def __init__(self,zones):super().__init__(zones);self.curve=HorizonResidual(zones);box['model']=self
        def observe(self,t):
            box['index']+=1;super().observe(t);self.curve.observe(t,box['index'])
        def queue(self,x,t,interval_mode):
            super().queue(x,t,interval_mode)
            e,c,past,previous,b=box['frame'];forcing=self.base.background(b,1)
            self.curve.queue(e,c,past,t,previous,self.base.gain,forcing,box['index'])
        def forecast(self,extractor,current,t,b,previous,candidate,horizon,age_mode,current_mode,enabled=True):
            old=super().forecast(extractor,current,t,b,previous,candidate,horizon,age_mode,current_mode,enabled)
            if horizon==7 and 'reference' not in box:box['reference']=copy.deepcopy(candidate)
            if enabled:
                self.curve.set_frame(box['index'],age_mode)
                reference=previous if horizon==1 else box['reference'];past=box['past']
                values=np.stack([self.curve.forecast(self,extractor,current,past,t,b,previous,reference,candidate,horizon,kind) for kind in ('baseline','age_only','curve')])
                if horizon==1:
                    box['frame']=(extractor,current,past,previous,b)
                    box['points'].append(values[:,0]);box['tags'].append(self.curve.tag() or (-1,-1))
                    if box['index']==865:box['checkpoint']=dict(counts=self.curve.counts.tolist(),weights=self.curve.weights.tolist(),tag=self.curve.tag())
                elif horizon==7:box['paths'].append(values[:,1:])
                else:raise ValueError('Unexpected horizon')
            return old
    symbol=module.ScheduleForcing;module.ScheduleForcing=Instrumented;oldout=original.OUT;original.OUT=replay;PublicRoomFeatures.context=context
    try:original.worker(index)
    finally:module.ScheduleForcing=symbol;original.OUT=oldout;PublicRoomFeatures.context=oldcontext
    before=json.loads((OLD/(key+'.json')).read_text());after=json.loads((replay/(key+'.json')).read_text())
    for name in ('branches','checkpoint','exact_scalar_steps','exact_old_prediction_frames','inherited_gain_exact'):
        if before[name]!=after[name]:raise ValueError('Horizon learner changed sharedcontrol '+name)
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as a,np.load(replay/(key+'.npz'),allow_pickle=False) as b,np.load(ALIGN/(key+'.npz'),allow_pickle=False) as aligned:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Old shared arrays changed')
        if len(box['points'])!=881 or not np.array_equal(np.asarray(box['points'])[:,0],aligned['predictions'][:,3]):raise ValueError('Stable aligned baseline changed')
    if len(box['paths'])!=3:raise ValueError('Missing branch paths')
    learner=box['model'].curve;arrays=OUT/(key+'.npz')
    np.savez_compressed(arrays,index=np.arange(1,882),predictions=np.array(box['points']),tags=np.array(box['tags']),weights=learner.weights,counts=learner.counts,covariance=learner.covariance)
    write(arrays.with_suffix('.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrays),
        old_control_exact=True,aligned_baseline_exact=True,exact_scalar_steps=882,models=NAMES,checkpoint=box['checkpoint'],
        labels=learner.labels,paths=[p.tolist() for p in box['paths']]))
    print('HORIZON_RESIDUAL_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked horizon sources changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            d=json.loads(p.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(p.with_suffix('.npz')):raise ValueError('Stale horizon output')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Horizon residual failed: '+key)
    print('ALL_HORIZON_RESIDUALS_COMPLETE',flush=True)


if __name__=='__main__':main()

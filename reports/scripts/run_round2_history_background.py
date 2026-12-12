"""Fixed 2x2 baseline-history/mode ablation, shadowed against old horizon curves."""
import argparse
import json
import shutil
import subprocess
import sys
import numpy as np
import run_round2_horizon_residual as original
from run_round2_room_dynamics import REPO,CASES,sha,write

OLD=original.OUT
OUT=REPO/'experiments/round2/analysis/history_background'
NAMES=('aligned_baseline','mode_only','history_only','history_mode')


def plan():
    return dict(cases=CASES,steps=882,models=NAMES,primary='history_mode',seed=20261202,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_history_background.py','test_round2_history_background.py','run_round2_history_background.py','review_round2_history_background.py')},
        old_protocol_sha256=sha(OLD/'protocol.json'),old_review_sha256=sha(OLD/'verified_review.json'),
        inputs={('__'.join(c)):dict(json=sha(OLD/('__'.join(c)+'.json')),arrays=sha(OLD/('__'.join(c)+'.npz'))) for c in CASES},
        model='Direct signed residual RLS perhorizon1..7 andVAV. Publicfeatures=[1,receivedtrend,fastgap/3,slowgap/3] inheritedscales;ridge10,forget.999,zero,48labelsminimum perhorizon. Stableorigins only(noeventage0..6); discard modecrossingpendinglabels BEFORE update. Separate oldsettings eventRLS ridge.1,forget.999 on residual minus FROZEN origin-historyprediction. Origin baselinegain/forcing/publiccontextfrozen, historicalactualcommands only.',
        difference_from_prior='No recursive ARX thermalintegration and no retroactive labelrecalculation with newer gains. Direct labels of frozenorigin baseline; separatestable-historyhead fromeventhead. No privateair/mass/peopleheat/reward. Reset percase. No parametersearch/firsteventexclusion/learneddecay.',
        checks='AlloldV12scalar/shared andcurvearrays/labels/checkpoints/paths exact. Newbaseline andmode_only bitwisematcholdbaseline/curve. ReconstructRLSfromlabelarrays,stablemodecoverage,ownhorizonlabeldelay,originfeatures andfrozenbackground subtraction,checkpointpastonly. Oldresponse retained3e-12.',
        gates='Keep12priorgates. Pooledoverall/occupied/arrival >=5%betterbestprior incloldcurve; percaseoverall<=1%,arrival<=5%. Checkpoint>=25%betteroriginallegacy and<=5%regressionbestshared/directional/oldcurve. Endpoint>=5%betterbestpriorincloldcurve,percase<=5%; effects pooled/SAT/pressure<=1%regressionanchor+1e-12. Primaryhistory_mode fixed,notselectedamongfourarms.',
        scope='Four exposedprefixes/twobuildings/reusedbranchphysicaltargets. Forecastscreen only,notindependentvalidation orclosedloopcomfort/Kagglegain. No automaticnotebook/controller.')


def worker(index):
    import round2_horizon_residual as module
    from round2_history_background import HistoryBackground,history_features
    key='__'.join(CASES[index]);replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    oldclass=module.HorizonResidual;box=dict(points=[],paths=[],features=[])
    class Recorded(oldclass):
        def __init__(self,n):super().__init__(n);self.history=HistoryBackground(n);box['model']=self
        def observe(self,t,i):
            super().observe(t,i)
            if i>0:self.history.observe(t,i) # frame0 has no previous command/forecast
        def set_frame(self,i,mode):super().set_frame(i,mode);self.history.set_frame(i,mode)
        def forecast(self,model,e,current,past,t,b,previous,reference,candidate,horizon,kind='curve'):
            value=super().forecast(model,e,current,past,t,b,previous,reference,candidate,horizon,kind)
            if kind=='curve':
                baseline=super().forecast(model,e,current,past,t,b,previous,reference,candidate,horizon,'baseline')
                new=np.stack([baseline,value,self.history.forecast(model,e,current,past,t,b,previous,reference,candidate,horizon,False),
                    self.history.forecast(model,e,current,past,t,b,previous,reference,candidate,horizon,True)])
                if horizon==1:
                    box['points'].append(new[:,0]);box['features'].append(history_features(b));box['b']=b.copy()
                    if self.index==865:box['checkpoint']=dict(weights=self.history.weights.copy(),cov=self.history.cov.copy(),counts=self.history.counts.copy(),
                        mode_weights=self.history.mode_weights.copy(),mode_cov=self.history.mode_cov.copy(),mode_counts=self.history.mode_counts.copy())
                elif horizon==7:box['paths'].append(new[:,1:])
                else:raise ValueError('Unexpected horizon')
            return value
        def queue(self,e,current,past,t,previous,gain,forcing,i):
            super().queue(e,current,past,t,previous,gain,forcing,i)
            self.history.queue(e,current,past,t,previous,gain,forcing,box['b'],i)
    saved=original.OUT;original.OUT=replay;module.HorizonResidual=Recorded
    try:original.worker(index)
    finally:original.OUT=saved;module.HorizonResidual=oldclass
    old=json.loads((OLD/(key+'.json')).read_text());new=json.loads((replay/(key+'.json')).read_text())
    for k in ('labels','paths','checkpoint','exact_scalar_steps','old_control_exact','aligned_baseline_exact'):
        if old[k]!=new[k]:raise ValueError('History learner altered old '+k)
    predictions=np.asarray(box['points'])
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as a,np.load(replay/(key+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Old arrays differ')
        if not np.array_equal(predictions[:,0],a['predictions'][:,0]) or not np.array_equal(predictions[:,1],a['predictions'][:,2]):raise ValueError('Disabled arm parity differs')
    m=box['model'].history;labels=m.background_labels;arrayfile=OUT/(key+'.npz')
    checkpoint={'checkpoint_'+k:v for k,v in box['checkpoint'].items()}
    np.savez_compressed(arrayfile,index=np.arange(1,882),predictions=predictions,features=box['features'],
        weights=m.weights,cov=m.cov,counts=m.counts,mode_weights=m.mode_weights,mode_cov=m.mode_cov,mode_counts=m.mode_counts,
        label_origin=[r['origin'] for r in labels],label_index=[r['label_index'] for r in labels],label_h=[r['horizon'] for r in labels],
        label_x=[r['x'] for r in labels],label_y=[r['residual'] for r in labels],**checkpoint)
    write(arrayfile.with_suffix('.json'),dict(status='complete_exact_replay',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrayfile),
        all_old_outputs_exact=True,models=NAMES,event_labels=m.event_labels,paths=[p.tolist() for p in box['paths']]))
    print('HISTORY_BACKGROUND_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    locked=json.loads(json.dumps(plan()));file=OUT/'protocol.json'
    if file.exists() and json.loads(file.read_text())!=locked:raise ValueError('Locked protocol differs')
    if not file.exists():write(file,locked)
    if a.worker is not None:worker(a.worker);return
    for i,c in enumerate(CASES):
        key='__'.join(c);result=OUT/(key+'.json')
        if result.exists():
            d=json.loads(result.read_text())
            if d['protocol_sha256']!=sha(file) or d['arrays_sha256']!=sha(result.with_suffix('.npz')):raise ValueError('Stale result')
            continue
        with (OUT/(key+'.log')).open('w') as log:r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('History worker failed '+key)
    print('ALL_HISTORY_BACKGROUNDS_COMPLETE',flush=True)


if __name__=='__main__':main()

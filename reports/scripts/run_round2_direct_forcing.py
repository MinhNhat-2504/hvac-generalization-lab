"""Read-only replay of frozen active states with one new online forcing model."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import run_round2_hybrid_active_branches as original
from run_round2_room_dynamics import REPO,CASES,sha,write

OLD=original.ACTIVE
OUT=REPO/'experiments/round2/analysis/direct_forcing'


def plan():
    return dict(cases=CASES,checkpoints=[865]*4,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_direct_forcing.py','run_round2_direct_forcing.py','review_round2_direct_forcing.py')},
        original_active_protocol_sha256=sha(OLD/'protocol.json'),original_active_review_sha256=sha(OLD/'verified_review.json'),
        original_case_sha256={('__'.join(c)):sha(OLD/('__'.join(c)+'.json')) for c in CASES},
        model='One model, no search. Positive4input gains from RLS on first-differenced thermal increments and public input changes; ridge.1,forget.999. Direct background models horizons1and7,8originfeatures,ridge10,forget.999,min48labels. Background normal equations adjust past residuals under current gains. No freeflow/fan input-response coefficients. Zero initial gains.',
        training='Update only after next received target. Horizon7 background labels available only after7received observations; pastrealised air/reheat/outside/occupancy input sums used only at label arrival. Never branch outcomes or private temperatures. Reset all statistics per episode.',
        forecast='Predict direct horizon-specific cumulative background, distribute uniformly overh, integrate learned public thermal inputs from projectedT. First step previouscommand compensates sensor age; next6candidateheldcommands, future publicdisturbances fixed at last received values. No gain multiplier fitted from Phoenix branches.',
        budget='Four exactV12/publicforecast prefixes to865 plus unchanged three6step branches each, oneCPUworker. Factual scores on common indices288..865 only, not old7day means. No learned commands toV12.',
        gates='Retain5%pooled factualoverall/occupiedMAE gain, <=1%percaseoverall regression; >=5%endpointgain and <=5%percaseendpoint regression; >=2informativecaseeffects>=.02K. Also require>=5%backgroundconstantreferenceMAEgain and >=5%actioneffectMAEgain vsbestprior6predictors/zeroresponse. Fullvalidcoverage. No automatic control or notebook qualification.',
        scope='Four reused exposed states in two buildings. New architectural hypothesis motivated by prior failures, not independent validation, physically identified capacitance or a calibrated safety model.')


def worker(index):
    from round2_room_dynamics import RoomDynamics,PublicRoomFeatures
    from round2_direct_forcing import DirectForcing
    key='__'.join(CASES[index]);replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    if not (replay/'protocol.json').exists():shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    box=dict(points=[],paths=[]);observe=RoomDynamics.observe;queue=RoomDynamics.queue;features=PublicRoomFeatures.features;forecast=RoomDynamics.forecast
    def observed(self,t):
        observe(self,t)
        if 'model' not in box:box['model']=DirectForcing(len(t))
        box['model'].observe(t)
    def feature_frame(self,*args):
        result=features(self,*args);box['frame']=(self,args[4],args[5],np.array(args[0],copy=True));return result
    def queued(self,x,t):
        model=box['model'];extractor,context,action,received=box['frame']
        if not np.array_equal(received,t):raise ValueError('Public feature frame misaligned')
        b=model.background_features(x);point=model.forecast(extractor,context,t,b,action,action,1)[0]
        queue(self,x,t);model.queue(x,t);box['points'].append(point)
    def projected(self,extractor,context,t,trend,previous,candidate,steps=6):
        old=forecast(self,extractor,context,t,trend,previous,candidate,steps)
        if steps!=6:raise ValueError('Unexpected active horizon')
        model=box['model'];new=model.forecast(extractor,context,t,model.latest_b,previous,candidate,7)
        box['paths'].append(new[1:]);return old
    RoomDynamics.observe=observed;RoomDynamics.queue=queued;PublicRoomFeatures.features=feature_frame;RoomDynamics.forecast=projected;original.ACTIVE=replay
    try:original.worker(index)
    finally:
        RoomDynamics.observe=observe;RoomDynamics.queue=queue;PublicRoomFeatures.features=features;RoomDynamics.forecast=forecast;original.ACTIVE=OLD
    old=json.loads((OLD/(key+'.json')).read_text());new=json.loads((replay/(key+'.json')).read_text())
    if old['trials']!=new['trials'] or old['public_occupants']!=new['public_occupants']:raise ValueError('Read-only replay changed frozen branch/occupancy')
    if new['exact_prediction_frames']!=865 or new['exact_original_prefix_steps']!=865 or len(box['points'])!=865:raise ValueError('Incomplete causal replay')
    if len(box['paths'])!=4 or not np.array_equal(box['paths'][0],box['paths'][1]):raise ValueError('Reference forecast not reproducible')
    model=box['model'];arrays=OUT/(key+'.npz')
    np.savez_compressed(arrays,index=np.arange(1,866),predictions=np.array(box['points']),gain=model.gain,excitation=model.excitation)
    write(OUT/(key+'.json'),dict(status='complete_exact_replay',protocol_sha256=sha(OUT/'protocol.json'),arrays_sha256=sha(arrays),
        original_case_sha256=sha(OLD/(key+'.json')),paths=[p.tolist() for p in box['paths'][1:]],
        gain_samples=model.gain_samples,background_samples={str(h):s['samples'] for h,s in model.bg.items()},
        exact_original_prefix_steps=865,exact_public_prediction_frames=865,original_branch_targets_unchanged=True))
    print('DIRECT_FORCING_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);protocol=plan();path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Locked direct model/source differs')
    if not path.exists():write(path,protocol)
    if args.worker is not None:worker(args.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);result=OUT/(key+'.json')
        if result.exists():
            d=json.loads(result.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(result.with_suffix('.npz')):raise ValueError('Stale forcing output')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            proc=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError('Direct forcing worker failed: '+key)
    print('DIRECT_FORCING_ALL_COMPLETE',flush=True)


if __name__=='__main__':main()

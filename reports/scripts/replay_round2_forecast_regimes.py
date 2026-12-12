"""Read-only instrumentation via in-memory hooks; preserve locked forecast study."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import run_round2_room_dynamics as original
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write

OUT=REPO/'experiments/round2/analysis/forecast_regimes'
OLD=original.OUT


def plan():
    return dict(status='locked_diagnostic_plan',original_protocol_sha256=sha(OLD/'protocol.json'),
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('replay_round2_forecast_regimes.py','round2_forecast_regimes.py')},
        cases=CASES,steps=2016,burnin=288,
        fan='Previous command explaining next aged sensor; first6consecutive5min steps after on/off are entry, otherwise steady. Burnin discards initial unknown history.',
        modes='Disjoint public command proxies: fanoff, coolingonly, reheatonly, simultaneouscooling+reheat,neutral/warm. Cooling iff fanon,flow>1e-8m3/s,estimatedmixedairSupply-roomT<-.2K. Reheat iff fanon and reheatfeature>1e-5. No private thermal state labels.',
        analysis='Same saved predictions/targets must replay exactly. Report all groups, counts, bias,MAE,RMSE,median,p90,p99; additive occupied excess error versus fixedlinear comparator. Also per-case and largest feature-contribution magnitudes. No group-selected control, no changed original gate, no independent validation claim.')


def worker(index):
    import numpy as np
    from round2_room_dynamics import RoomDynamics
    from round2_forecast_regimes import RegimeLabels
    if json.loads((OLD/'protocol.json').read_text())!=json.loads(json.dumps(original.plan())):raise ValueError('Original locked source differs')
    replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    if not (replay/'protocol.json').exists():shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    original.OUT=replay;labels=RegimeLabels();frames=[];queue=RoomDynamics.queue
    def capture(self,x,t):
        queue(self,x,t);fan,mode,age,gap=labels.update(x)
        frames.append((np.array(x,copy=True),self.weights*x,fan,mode,age,gap))
    RoomDynamics.queue=capture
    try:original.worker(index)
    finally:RoomDynamics.queue=queue;original.OUT=OLD
    key='__'.join(CASES[index]);path=OUT/(key+'.npz')
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as old,np.load(replay/(key+'.npz'),allow_pickle=False) as new:
        for k in old.files:
            if not np.array_equal(old[k],new[k]):raise ValueError('Instrumentation changes original array: '+k)
        if len(frames)!=len(old['index']):raise ValueError('Unexpected instrumentation sample count')
        features=np.array([r[0] for r in frames]);contrib=np.array([r[1] for r in frames])
        reconstructed=old['predictions'][:,0,:]+contrib.sum(axis=2)
        if not np.allclose(reconstructed,old['predictions'][:,3,:],rtol=0,atol=1e-12):raise ValueError('Model contributions do not close')
        np.savez_compressed(path,index=old['index'],features=features,contributions=contrib,
            fan_state=np.array([r[2] for r in frames]),mode=np.array([r[3] for r in frames]),
            age=np.array([r[4] for r in frames]),supply_gap=np.array([r[5] for r in frames]))
    oldj=json.loads((OLD/(key+'.json')).read_text());newj=json.loads((replay/(key+'.json')).read_text())
    if oldj['branches']!=newj['branches']:raise ValueError('Counterfactual branches changed')
    write(path.with_suffix('.json'),dict(status='complete_exact_replay',protocol_sha256=sha(OUT/'protocol.json'),
        original_arrays_sha256=sha(OLD/(key+'.npz')),arrays_sha256=sha(path),frames=len(frames),
        exact_prediction_and_target_replay=True,exact_counterfactual_replay=True))
    print('REGIME_REPLAY_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    protocol=plan();path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Diagnostic plan changed')
    if not path.exists():write(path,protocol)
    if args.worker is not None:worker(args.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);result=OUT/(key+'.json')
        if result.exists():
            d=json.loads(result.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(result.with_suffix('.npz')):raise ValueError('Stale replay')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Regime replay failed: '+key)
    print('ALL_REGIME_REPLAYS_COMPLETE',flush=True)


if __name__=='__main__':main()

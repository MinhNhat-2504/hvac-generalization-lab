"""Read-only paired readout ablation: identical gain updates, new latent anchor."""
import argparse
import json
import subprocess
import sys
import numpy as np
import run_round2_direct_forcing as replay
from run_round2_room_dynamics import REPO,CASES,sha,write

DIRECT=replay.OUT
OUT=REPO/'experiments/round2/analysis/anchored_forcing'


def plan():
    return dict(cases=CASES,checkpoints=[865]*4,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_anchored_forcing.py','run_round2_anchored_forcing.py','review_round2_anchored_forcing.py','round2_direct_forcing.py','run_round2_direct_forcing.py')},
        direct_review_sha256=sha(DIRECT/'verified_review.json'),
        rule='One fixed velocityform. Latentforcing=latestreceivedtemperatureincrement-currentgain dot previouslyrealisedinput. Holdlatentforcing for7steps; unchangedprojectedthermalinput integration, sensor-age previouscommand first then6candidatecommands. No new fitted constant, trenddecay, gain multiplier or parameter search.',
        controls='Exactly same DirectForcing gain RLS update/ridge.1/forget.999/reset/data. Final gains and excitation arrays must match prior directmodel bitwise in everycase. Fittedhorizonbackground statistics remain computed but unused. AllV12 prefixes and originalbranch targets/forecasts exact.',
        budget='Four exposed commonprefixes to865 and same3six-step branches each, oneCPUworker. Factualindices288..865 only. No target/branch feedback into forecaster.',
        gates='Retain5%pooledoverall/occupiedMAEgain,1%percaseoveralllimit,5%allendpointgain,5%percaseendpointlimit,2informativecases. Background>=5%betterbestprior7. Response>=5%betterbestolder6/zero AND <=1%regression vs frozenDirect response, since responsehead is deliberately unchanged. Oldfailed gates unchanged; no automaticcontrol/notebook.',
        scope='Additional readout ablation on four repeatedly exposed states in two buildings, not independent validation or a safe policy.')


def worker(index):
    import round2_direct_forcing as model
    from round2_anchored_forcing import AnchoredForcing
    key='__'.join(CASES[index]);baseclass=model.DirectForcing;oldout=replay.OUT
    model.DirectForcing=AnchoredForcing;replay.OUT=OUT
    try:replay.worker(index)
    finally:model.DirectForcing=baseclass;replay.OUT=oldout
    with np.load(DIRECT/(key+'.npz'),allow_pickle=False) as old,np.load(OUT/(key+'.npz'),allow_pickle=False) as new:
        for name in ('gain','excitation','index'):
            if not np.array_equal(new[name],old[name]):raise ValueError('Readout altered fixed gain learner: '+name)
    path=OUT/(key+'.json');d=json.loads(path.read_text());d['gain_learner_exactly_unchanged']=True;d['direct_arrays_sha256']=sha(DIRECT/(key+'.npz'));write(path,d)
    print('ANCHORED_FORCING_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json';protocol=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Locked anchor model/source changed')
    if not path.exists():write(path,protocol)
    if args.worker is not None:worker(args.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);result=OUT/(key+'.json')
        if result.exists():
            d=json.loads(result.read_text())
            if d['protocol_sha256']!=sha(path) or d['arrays_sha256']!=sha(result.with_suffix('.npz')):raise ValueError('Stale anchor evidence')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Anchor worker failed: '+key)
    print('ALL_ANCHOR_REPLAYS_COMPLETE',flush=True)


if __name__=='__main__':main()

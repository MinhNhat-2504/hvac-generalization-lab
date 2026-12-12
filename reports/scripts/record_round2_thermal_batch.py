"""Read-only public-input records on four frozen V12 replays."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import run_round2_online_reheat as parent
from run_round2_history_signal import REPO,BASE,CASES,sha,write

OUT=BASE/'thermal_inputs'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(cases=CASES,steps=1152,parent_protocol_sha256=sha(parent.OUT/'protocol.json'),
        source_sha256=sha(__file__),
        parents={('__'.join(c)):sha(parent.OUT/('__'.join(c)+'.npz')) for c in CASES},
        method='Read-only instrumentation, original OnlineReheat updates unchanged. Record public receivedT,aligned dose,raw q/valve/SAT/water/pressure,comfort/fan/headcount strata and aligned public background. Every parent array, scalar and action must match. Reuse verified Denver7 public trace, no new environment branch. One sequential worker; no controller or independent cohort claim.')
    path=OUT/'protocol.json';value=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Trace protocol differs')
    if not path.exists():write(path,value)
    print('THERMAL_INPUT_PROTOCOL_LOCKED',sha(path),flush=True)


def worker(index):
    key='__'.join(CASES[index]);plan=json.loads((OUT/'protocol.json').read_text())
    if plan['source_sha256']!=sha(__file__) or plan['parents'][key]!=sha(parent.OUT/(key+'.npz')):raise ValueError('Frozen recorder differs')
    fields=('index','temperature','dose','stratum','raw','background')
    if CASES[index]==('building_train_1','denver_7'):
        path=BASE/'reheat_input_trace/public_trace.npz';audit=json.loads((path.parent/'recorder_review.json').read_text())
        if audit['arrays_sha256']!=sha(path) or not audit['all_parent_arrays_exact']:raise ValueError('Denver trace unverified')
        with np.load(path,allow_pickle=False) as a:data={n:a[n].copy() for n in fields}
        origin=sha(path)
    else:
        from round2_room_dynamics import RoomDynamics
        oldclass=parent.OnlineReheat;oldinputs=parent.public_inputs;oldqueue=RoomDynamics.queue;oldout=parent.OUT
        records=[];taps={};replay=OUT/'parent_replay';replay.mkdir(exist_ok=True)
        shutil.copyfile(oldout/'protocol.json',replay/'protocol.json')
        class Recorder(oldclass):
            def queue(self,t,u,h,stratum,i):
                super().queue(t,u,h,stratum,i)
                raw=taps[id(h)][1];taps.clear()
                records.append(dict(index=i,temperature=np.array(t,copy=True),dose=self.doses(u,h).copy(),stratum=np.array(stratum,copy=True),raw=raw,background=None))
        def inputs(*args):
            result=oldinputs(*args);taps[id(result[1])]=(result[1],result[2].copy());return result
        def queue(self,x,t):
            oldqueue(self,x,t)
            if records[-1]['background'] is not None or not np.array_equal(t,records[-1]['temperature']):raise ValueError('Background clock differs')
            records[-1]['background']=np.array(x,copy=True)
        parent.OnlineReheat=Recorder;parent.public_inputs=inputs;RoomDynamics.queue=queue;parent.OUT=replay
        try:parent.worker(index)
        finally:parent.OnlineReheat=oldclass;parent.public_inputs=oldinputs;RoomDynamics.queue=oldqueue;parent.OUT=oldout
        with np.load(oldout/(key+'.npz'),allow_pickle=False) as a,np.load(replay/(key+'.npz'),allow_pickle=False) as b:
            if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Recorder changes parent outputs')
        if len(records)!=1151 or any(r['background'] is None for r in records):raise ValueError('Incomplete trace')
        data={n:np.asarray([r[n] for r in records]) for n in fields};origin=sha(replay/(key+'.npz'))
    with np.load(parent.OUT/(key+'.npz'),allow_pickle=False) as a:
        if not np.array_equal(a['index'],data['index']) or not np.array_equal(a['predictions'][:,0],data['temperature']):raise ValueError('Public input clock differs')
    path=OUT/(key+'.npz');np.savez_compressed(path,**data)
    write(path.with_suffix('.json'),dict(status='complete_exact_replay',arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),parent_arrays_sha256=origin,exact_scalar_steps=1152,public_frames=1151))
    print('THERMAL_PUBLIC_TRACE_VERIFIED',key,flush=True)


def run():
    plan=json.loads((OUT/'protocol.json').read_text())
    if plan['source_sha256']!=sha(__file__) or plan['parent_protocol_sha256']!=sha(parent.OUT/'protocol.json'):raise ValueError('Recorder lock differs')
    for i,case in enumerate(CASES):
        key='__'.join(case);meta=OUT/(key+'.json')
        if meta.exists():
            r=json.loads(meta.read_text())
            if r['arrays_sha256']!=sha(meta.with_suffix('.npz')) or r['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Stale trace')
            continue
        write(OUT/'status.json',dict(status='running',completed=i,total=4,case=key))
        with (OUT/(key+'.log')).open('w') as log:
            code=subprocess.run([sys.executable,'-u',__file__,'worker','--index',str(i)],stdout=log,stderr=subprocess.STDOUT).returncode
        if code:
            write(OUT/'status.json',dict(status='failed',case=key));raise RuntimeError('Recorder failed '+key)
    write(OUT/'status.json',dict(status='complete_verified',completed=4,total=4))
    print('FOUR_THERMAL_INPUTS_VERIFIED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run','worker'));p.add_argument('--index',type=int);a=p.parse_args()
    worker(a.index) if a.command=='worker' else globals()[a.command]()

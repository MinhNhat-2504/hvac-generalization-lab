"""One exact Denver7 replay with public-input/expert read-only recording."""
import json
import shutil
import sys
import numpy as np
import run_round2_online_reheat as original
from run_round2_room_dynamics import REPO,CASES,sha,write
from round2_reheat_recorder import RecordedReheat

PARENT=original.OUT
OUT=REPO/'experiments/round2/analysis/reheat_input_trace'
KEY='building_train_1__denver_7'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((PARENT/'protocol.json').read_text())
    for n,digest in protocol['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Frozen parent source differs '+n)
    parent_meta=json.loads((PARENT/(KEY+'.json')).read_text())
    if parent_meta['arrays_sha256']!=sha(PARENT/(KEY+'.npz')):raise ValueError('Parent arrays differ')
    sources=('round2_reheat_recorder.py','test_round2_reheat_recorder.py','replay_round2_reheat_inputs.py','review_round2_reheat_inputs.py')
    plan=dict(sources={n:sha(REPO/'reports/scripts'/n) for n in sources},parent_protocol_sha256=sha(PARENT/'protocol.json'),
        parent_arrays_sha256=sha(PARENT/(KEY+'.npz')),case=KEY,steps=1152,
        method='Exactly one frozen nativeV12Denver7 replay. In-memory substitution of read-only recorder;allparentarrays mustmatchbitwise,existingCSV/actionshadow checks retained. Logorigin/labelindices,receivedT,22doses,publicrawflow/valve/inlet/water/pressure,priorcommands,strata,aligned11backgroundfeatures,pre-target-labelgain/loss/expertprediction/weights,updateeligibility. Covariance snapshots beforelabels atorigins288,576,864,1151 andterminal;reconstructfromloggeddoses/eligibility andchecksnapshots. No privateenvstate/reward as recorderlearninginput. Finalpending label isNOT fed tolearner.',
        analysis='Allregions using>=48eligible reheat-active labeledrows;fixedrelativeSVDtol1e-8,rankalone notidentifiability proof. Conditionalshapegeometry afterknownnonheatinputdiffs and separatelypublictrend/history level/diffs;scale-invariantnearproportionalresidualpairs tolerance1e-8. Verify rawdoseformula,temperatureloss/weights/predictions andcovariancerecurrence. No controller/threshold/gate/weight-temperature edit; exposed diagnostic,notcausalorindependentvalidation.')
    lock=OUT/'trace_protocol.json';expected=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Recorder plan differs')
    if not lock.exists():write(lock,expected)
    replay=OUT/'parent_replay';replay.mkdir(exist_ok=True);shutil.copyfile(PARENT/'protocol.json',replay/'protocol.json')
    oldclass=original.OnlineReheat;oldinputs=original.public_inputs;box={};taps={}
    from round2_room_dynamics import RoomDynamics
    oldqueue=RoomDynamics.queue
    def model(n):
        obj=RecordedReheat(n);box['model']=obj;return obj
    def inputs(e,context,t,action):
        result=oldinputs(e,context,t,action)
        taps[id(result[1])]=(result[1],result[2].copy(),{k:np.array(v,copy=True) for k,v in action.items()})
        return result
    queue=RecordedReheat.queue
    def recordqueue(self,t,u,heat,stratum,index):
        queue(self,t,u,heat,stratum,index)
        _,raw,action=taps[id(heat)];self.records[-1]['raw']=raw
        self.records[-1]['continuous_command']=action['continuous_action'];self.records[-1]['discrete_command']=action['discrete_action']
        taps.clear()
    def background(self,x,t):
        oldqueue(self,x,t);r=box['model'].records[-1]
        if r['background'] is not None or not np.array_equal(t,r['temperature']):raise ValueError('Background recorder alignment differs')
        r['background']=np.array(x,copy=True)
    original.OnlineReheat=model;original.public_inputs=inputs;RecordedReheat.queue=recordqueue;RoomDynamics.queue=background;original.OUT=replay
    try:original.worker(CASES.index(('building_train_1','denver_7')))
    finally:
        original.OnlineReheat=oldclass;original.public_inputs=oldinputs;RecordedReheat.queue=queue;RoomDynamics.queue=oldqueue;original.OUT=PARENT
    with np.load(PARENT/(KEY+'.npz'),allow_pickle=False) as a,np.load(replay/(KEY+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Recorder changed parent output')
    obj=box['model'];records=obj.records
    if len(records)!=1151 or any(r['raw'] is None or r['background'] is None for r in records):raise ValueError('Incomplete public trace')
    fields=('index','temperature','dose','stratum','origin_gain','origin_loss','expert_temperature','weights','expert_valid','label_index','label_temperature','eligible','raw','background','continuous_command','discrete_command')
    data={k:np.asarray([r[k] for r in records]) for k in fields}
    data.update(covariance_snapshot_index=[i for i,_ in obj.cov_snapshots],covariance_snapshots=np.array([c for _,c in obj.cov_snapshots]),
        terminal_covariance=obj.cov,terminal_gain=obj.gain,terminal_loss=obj.loss,terminal_count=obj.count,terminal_excited=obj.excited)
    target=OUT/'public_trace.npz';np.savez_compressed(target,**data)
    write(OUT/'recorder_review.json',dict(status='complete_exact_replay',protocol_sha256=sha(lock),source_sha256=sha(__file__),arrays_sha256=sha(target),
        parent_arrays_sha256=sha(PARENT/(KEY+'.npz')),all_parent_arrays_exact=True,exact_scalar_steps=1152,old_aligned_exact_frames=881,
        queued_public_frames=len(records),consumed_public_labels=obj.labels,scope=plan['analysis']))
    print('PUBLIC_REHEAT_TRACE_EXACT',len(records),'frames;parent outputs all exact',flush=True)


if __name__=='__main__':main()

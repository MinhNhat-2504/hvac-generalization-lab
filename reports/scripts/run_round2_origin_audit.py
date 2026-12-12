"""Exactly replay Denver horizon residuals; record 289/577/865 origin states."""
import copy
import json
import os
import shutil
import sys
import numpy as np
import run_round2_horizon_residual as original
from run_round2_room_dynamics import REPO,ROOT,sha,write
from round2_origin_audit import trace,reanchor

OUT=REPO/'experiments/round2/analysis/origin_audit'
OLD=original.OUT
CASE='building_train_8__denver_6'
ORIGINS=(289,577,865)


def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(case=CASE,origins=ORIGINS,steps=882,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_origin_audit.py','run_round2_origin_audit.py','test_round2_origin_audit.py')},
        old_protocol_sha256=sha(OLD/'protocol.json'),old_review_sha256=sha(OLD/'verified_review.json'),
        method='Read-only exact replay. Capture public gain/covariance/excitation/previousdelta/previousinput/forcing/OAT/water/occupancy/receivedT atthreeonsets; physical air and solver mass only diagnostic, neverlearnerinputs. Reconstruct seven historicalbaseline steps fromactuallyrealisedcommands and originfrozencontexts. 3x3gain swaps withrecipientdelta/u reanchored are hindsight arithmetic, NOT deployablemodels, training, independentvalidation or causalthermalinterventions.',
        scope='One exposed Denver prefix. No fitted coefficients, selectedrecency, gatechanges or controller/notebook. Physicalstate not usedbyforecaster.')
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Audit protocol changed')
    if not path.exists():write(path,protocol)
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    import round2_schedule_forcing as schedule
    from round2_horizon_residual import HorizonResidual
    box=dict(index=-1,states={},commands={},contexts={})
    oldload=ev.load_hybrid_environment
    def load(*args,**kwargs):
        env=oldload(*args,**kwargs);box['env']=env;return env
    oldclass=schedule.ScheduleForcing
    class Recorded(oldclass):
        def observe(self,t):box['index']+=1;return super().observe(t)
        def forecast(self,e,c,t,b,previous,candidate,horizon,age_mode,current_mode,enabled=True):
            value=super().forecast(e,c,t,b,previous,candidate,horizon,age_mode,current_mode,enabled)
            index=box['index']
            if enabled and horizon==1 and index in ORIGINS:
                m=self.base;sim=box['env'].building.simulator;grid=sim.building.temp
                massfield=np.full(grid.size,np.nan);selected=sim._solver._mass_coupling>0
                massfield[sim._solver._solved[selected]]=sim._solver._mass_temp[selected];massfield=massfield.reshape(grid.shape)
                physical=[];mass=[];ids=[]
                means=sim.building.get_zone_average_temps()
                for v,_,_,_ in e.zones:
                    rooms=[z for z in sim.hvac.get_zones_for_vav(v) if z in means]
                    coords=[xy for z in rooms for xy in sim.building.room_dict[z]]
                    ix=tuple(np.array(coords,dtype=int).T)
                    physical.append(float(grid[ix].mean()))
                    vals=massfield[ix];vals=vals[np.isfinite(vals)]
                    mass.append(float(vals.mean()) if vals.size else None);ids.append(v)
                outside=np.zeros(len(t));fan=np.zeros(len(t))
                for h in c['handlers']:
                    outside[h['positions']]=h['outside'];fan[h['positions']]=previous['discrete_action'][h['ctrl']['run_discrete_idx']]
                box['states'][index]=dict(origin=index,temperature=t.copy(),delta=m.previous_delta.copy(),previous_u=m.previous_u.copy(),
                    gain=m.gain.copy(),gain_cov=m.gain_cov.copy(),excitation=m.excitation.copy(),gain_samples=m.gain_samples,
                    forcing=m.background(b,1),features=b.copy(),public=dict(outside=outside,water=c['water'],occupants=c['occupants'],fan=fan),
                    physical_diagnostic_only=dict(room_air_K=physical,room_mass_K=mass,global_mass_K=float(sim._solver.interior_mass_temp.mean())),
                    vav_ids=ids)
                box['extractor']=e
            return value
    oldqueue=HorizonResidual.queue
    def queue(self,e,c,past,t,previous,gain,forcing,index):
        if any(origin<=index<origin+7 for origin in ORIGINS):
            box['commands'][index]=copy.deepcopy(previous)
            if index in ORIGINS:box['contexts'][index]=(copy.deepcopy(c),copy.deepcopy(past))
        return oldqueue(self,e,c,past,t,previous,gain,forcing,index)
    replay=OUT/'replays';replay.mkdir(exist_ok=True);shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    savedout=original.OUT;original.OUT=replay;ev.load_hybrid_environment=load;schedule.ScheduleForcing=Recorded;HorizonResidual.queue=queue
    try:original.worker(1)
    finally:original.OUT=savedout;ev.load_hybrid_environment=oldload;schedule.ScheduleForcing=oldclass;HorizonResidual.queue=oldqueue
    before=json.loads((OLD/(CASE+'.json')).read_text());after=json.loads((replay/(CASE+'.json')).read_text())
    for field in ('labels','paths','checkpoint','exact_scalar_steps','old_control_exact','aligned_baseline_exact'):
        if before[field]!=after[field]:raise ValueError('Audit replay differs '+field)
    with np.load(OLD/(CASE+'.npz'),allow_pickle=False) as a,np.load(replay/(CASE+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Curve replay arrays differ')
    with np.load(original.OLD/(CASE+'.npz'),allow_pickle=False) as shared:targets=shared['targets'].copy()
    states=[];swaps=[]
    for origin in ORIGINS:
        d=box['states'][origin];current,past=box['contexts'][origin];commands=[box['commands'][i] for i in range(origin,origin+7)]
        tr=trace(box['extractor'],current,past,d['temperature'],commands,d['gain'],d['forcing'])
        actual=targets[origin-1:origin+6]
        labels=[next(l for l in before['labels'] if l['origin']==origin and l['horizon']==h)['residual'] for h in range(1,8)]
        if not np.allclose(actual-tr['path'],labels,rtol=0,atol=3e-12):raise ValueError('Frozen origin trace differs from historical labels')
        d.update(trace=tr,target=actual[-1],targets=actual,residual=actual[-1]-tr['path'][-1]);states.append(d)
        for source in ORIGINS:
            gain=box['states'][source]['gain'];forcing=reanchor(d['delta'],gain,d['previous_u'])
            swap=trace(box['extractor'],current,past,d['temperature'],commands,gain,forcing)
            if source==origin and not np.array_equal(swap['path'],tr['path']):raise ValueError('Native gain sham differs')
            swaps.append(dict(recipient_origin=origin,gain_origin=source,path=swap['path'],residual=actual[-1]-swap['path'][-1]))
    write(OUT/'capture.json',plain(dict(status='complete_exact_replay',protocol_sha256=sha(path),all_old_outputs_exact=True,
        original_json_sha256=sha(OLD/(CASE+'.json')),original_arrays_sha256=sha(OLD/(CASE+'.npz')),states=states,gain_swaps=swaps)))
    print('ORIGIN_AUDIT_COMPLETE',CASE,flush=True)


if __name__=='__main__':main()

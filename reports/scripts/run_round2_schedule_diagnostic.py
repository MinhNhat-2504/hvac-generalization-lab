"""Read-only exact replay with event and projected-input telemetry."""
import argparse
import json
import shutil
import subprocess
import sys
import numpy as np
import run_round2_schedule_forcing as original
from run_round2_room_dynamics import REPO,CASES,sha,write

OLD=original.OUT
OUT=REPO/'experiments/round2/analysis/schedule_diagnostic'


def plan():
    return dict(cases=CASES,sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_schedule_diagnostic.py','test_round2_schedule_diagnostic.py','run_round2_schedule_diagnostic.py','review_round2_schedule_diagnostic.py')},
        original_protocol_sha256=sha(OLD/'protocol.json'),original_review_sha256=sha(OLD/'verified_review.json'),
        inputs={('__'.join(c)):{'json':sha(OLD/('__'.join(c)+'.json')),'arrays':sha(OLD/('__'.join(c)+'.npz'))} for c in CASES},
        method='Read-only interception of existing observe/forecast. Capture mode-on/off labelled residual, prelabel gains/coefficient, postlabel coefficient. Capture7step publicinput contributions air,reheat,outside,occupancy for original and schedule forecasts at865. No model/source/parameter/command change.',
        checks='Alloriginal scalar,forecast,gain,branch checks retained. Every saved array,checkpoint andbranchpath must equal prior schedule run exactly. Reconstructed forecast paths must match. Signed effectdrift closes to4input-channel sums; split shiftedreference operatingpoint versus recursivecandidatefeedback.',
        scope='Posthoc diagnostic on samefour exposed cases, not new efficacy validation, model improvement or physical-causal attribution of MAE.')


def worker(index):
    from round2_schedule_forcing import ScheduleForcing
    from round2_direct_forcing import INPUT_COLUMNS
    key='__'.join(CASES[index]);replay=OUT/'replays';replay.mkdir(parents=True,exist_ok=True)
    if not (replay/'protocol.json').exists():shutil.copyfile(OLD/'protocol.json',replay/'protocol.json')
    box=dict(index=-1,events=[],paths=[]);observe=ScheduleForcing.observe;forecast=ScheduleForcing.forecast
    def observed(self,t):
        box['index']+=1;m=self.base;pending=m.frames[-1] if m.pending else None
        event=None
        if pending is not None and m.previous_delta is not None and self.realised_mode is not None:
            dm=self.pending_mode-self.realised_mode
            if dm:
                residual=np.asarray(t)-pending['temperature']-m.previous_delta-np.einsum('ni,ni->n',m.gain,pending['u']-m.previous_u)
                event=dict(label_index=box['index'],interval_mode=self.pending_mode,direction='on' if dm>0 else 'off',
                    signed_residual=residual.tolist(),signed_amplitude=(residual*dm).tolist(),before=self.coefficient.tolist())
        observe(self,t)
        if event is not None:event['after']=self.coefficient.tolist();box['events'].append(event)
    def projected(self,extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode,enabled=True):
        result=forecast(self,extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode,enabled)
        if horizon!=7:return result
        if box['index']!=865:raise ValueError('Unexpected projection origin')
        variant='schedule' if enabled else 'anchor';branch=len(box['paths'])//2
        v=np.array(t,copy=True);forcing=self.base.background(b,horizon)/horizon
        oldmode=age_mode if self.realised_mode is None else self.realised_mode
        contributions=[];inputs=[];states=[];same_reference=[];limited=[]
        ref=None if branch==0 else next(p for p in box['paths'] if p['variant']==variant and p['branch']==0)
        for j in range(7):
            a=previous if j==0 else candidate;states.append(v.copy())
            x=extractor.features(v,np.zeros_like(v),v,v,context,a);u=x[:,INPUT_COLUMNS]
            inputs.append(u);contributions.append(self.base.gain*u)
            r=v if ref is None else np.asarray(ref['states'][j])
            same_reference.append(extractor.features(r,np.zeros_like(r),r,r,context,a)[:,INPUT_COLUMNS])
            flags=np.zeros(len(v),dtype=bool)
            for handler in context['handlers']:
                c=handler['ctrl'];idx=handler['positions'];q=x[idx,7]
                returned=float(q@v[idx]/q.sum()) if q.sum()>0 else float(v[idx].mean())
                recirc=extractor.base.native(handler['recircnorm'],float(a['continuous_action'][c['recirc_idx']]))
                sat=extractor.base.native(handler['satnorm'],float(a['continuous_action'][c['temp_idx']]))
                flags[idx]=sat<=recirc*returned+(1-recirc)*handler['outside']
            limited.append(flags)
            mode=age_mode if j==0 else current_mode
            v=v+forcing+np.einsum('ni,ni->n',self.base.gain,u)
            if enabled:v=v+self.coefficient*(mode-oldmode)
            if not np.array_equal(v,result[j]):raise ValueError('Projected read-only reconstruction differs')
        box['paths'].append(dict(variant=variant,branch=branch,path=result.tolist(),states=np.array(states).tolist(),
            u=np.array(inputs).tolist(),contributions=np.array(contributions).tolist(),same_reference_u=np.array(same_reference).tolist(),
            sat_limited=np.array(limited).tolist(),gain=self.base.gain.tolist()))
        return result
    ScheduleForcing.observe=observed;ScheduleForcing.forecast=projected;oldout=original.OUT;original.OUT=replay
    try:original.worker(index)
    finally:ScheduleForcing.observe=observe;ScheduleForcing.forecast=forecast;original.OUT=oldout
    before=json.loads((OLD/(key+'.json')).read_text());after=json.loads((replay/(key+'.json')).read_text())
    for field in ('branches','checkpoint','exact_scalar_steps','exact_old_prediction_frames','inherited_gain_exact'):
        if before[field]!=after[field]:raise ValueError('Diagnostic changed '+field)
    with np.load(OLD/(key+'.npz'),allow_pickle=False) as a,np.load(replay/(key+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Diagnostic changed saved arrays')
    if len(box['paths'])!=6:raise ValueError('Missing projections')
    write(OUT/(key+'.json'),dict(status='complete_exact_replay',protocol_sha256=sha(OUT/'protocol.json'),
        original_json_sha256=sha(OLD/(key+'.json')),original_arrays_sha256=sha(OLD/(key+'.npz')),
        all_arrays_exact=True,events=box['events'],paths=box['paths']))
    print('SCHEDULE_DIAGNOSTIC_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked diagnostic changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);p=OUT/(key+'.json')
        if p.exists():
            if json.loads(p.read_text())['protocol_sha256']!=sha(path):raise ValueError('Stale diagnostic')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Schedule diagnostic failed: '+key)
    print('ALL_SCHEDULE_DIAGNOSTICS_COMPLETE',flush=True)


if __name__=='__main__':main()

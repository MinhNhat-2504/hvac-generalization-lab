"""Read-only replay instrumentation on the pinned patched simulator.

No controller feedback uses these private physical states. Replay scalar trace
must reproduce the original trace exactly before telemetry is accepted.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/thermal_diagnostic_v2'


def load_runner():
    spec=importlib.util.spec_from_file_location('locked_runner',ROOT/'run_round2_baselines.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    return r


def worker(task,stage):
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    import numpy as np
    from smart_buildings import evaluate as ev
    r=load_runner();state={};original_spec=importlib.util.spec_from_file_location
    original_load=ev.load_hybrid_environment
    folder=OUT/stage;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(r.job_key(task)+'.telemetry.jsonl')
    def traced_spec(name,*args,**kwargs):
        spec=original_spec(name,*args,**kwargs)
        if name=='frozen_policy':
            loader=spec.loader;original_exec=loader.exec_module
            def execute(module):
                original_exec(module);constructor=module.FinalPolicy
                def create(*a,**k):
                    policy=constructor(*a,**k);state['policy']=policy;return policy
                module.FinalPolicy=create
            loader.exec_module=execute
        return spec
    with path.open('w',encoding='utf-8') as output:
        def load(*args,**kwargs):
            env=original_load(*args,**kwargs);step=env.step;counter=0
            def observed_step(action):
                nonlocal counter
                p=state['policy'];sim=env.building.simulator
                clock=env.current_simulation_timestamp
                record=None
                if counter%12==0 or 4<=clock.hour<12:
                    grid=np.asarray(sim.building.temp)
                    mass=np.asarray(sim._solver._mass_temp)
                    # Unsolved cells are excluded when the solver provides a
                    # matching mask. Keep raw mean separate from room means.
                    active=np.asarray(sim._solver._mass_coupling)>0
                    selected=mass[active]
                    mass_grid=np.full(grid.shape,np.nan)
                    mass_grid.ravel()[sim._solver._solved[active]]=selected
                    record=dict(step=counter,clock=str(clock),epoch=clock.value/1e9,
                        zone_air_K={str(k):float(v) for k,v in sim.building.get_zone_average_temps().items()},
                        mass_K=dict(mean=float(np.mean(selected)),min=float(np.min(selected)),max=float(np.max(selected))),
                        grid_shape=list(grid.shape),mass_shape=list(mass.shape),
                        continuous_action=action['continuous_action'].tolist(),
                        discrete_action=action['discrete_action'].tolist(),
                        zone_integral={str(k):float(v) for k,v in getattr(p,'_zone_integral',{}).items()},
                        hold_left=np.asarray(getattr(p,'_hold_left',[])).tolist(),
                        allocations=getattr(p,'last_allocations',{}),
                        changed_action_steps=getattr(p,'changed_action_steps',None))
                    per_room={}
                    for room,coords in sim.building.room_dict.items():
                        coords=np.asarray(coords,dtype=int)
                        values=mass_grid[tuple(coords.T)]
                        values=values[np.isfinite(values)]
                        if len(values):per_room[str(room)]=float(np.mean(values))
                    record['zone_mass_K']=per_room
                result=step(action)
                if record is not None:
                    record['returned_reward']=float(result[1])
                    output.write(json.dumps(record,allow_nan=False,default=lambda x: x.tolist() if isinstance(x,np.ndarray) else float(x))+'\n')
                counter+=1
                return result
            env.step=observed_step;return env
        ev.load_hybrid_environment=load;importlib.util.spec_from_file_location=traced_spec
        try:
            r.worker(ROOT,stage,task)
        finally:
            ev.load_hybrid_environment=original_load
            importlib.util.spec_from_file_location=original_spec
    result=r.verify_result(ROOT,stage,task)
    if task['steps']==8640:
        reference=r.verify_result(ROOT,'training',task)
        if result['trace_sha256']!=reference['trace_sha256']:
            raise ValueError('Observer replay differs from original; telemetry NOT qualified')
    r.write(folder/(r.job_key(task)+'.audit.json'),dict(status='exact_replay_verified' if task['steps']==8640 else 'smoke_only',
        task=task,telemetry_sha256=r.digest(path),trace_sha256=result['trace_sha256'],
        scope='Read-only diagnostic of exposed failures, not a causal intervention or new efficacy evidence'))


def main():
    a=argparse.ArgumentParser();a.add_argument('--worker',type=int);a.add_argument('--smoke',action='store_true');args=a.parse_args()
    r=load_runner();manifest=r.check(ROOT)
    tasks=[t for t in manifest['stages']['training'] if t['building']=='building_train_8' and t['weather'] in ('denver_6','phoenix_4')]
    if len(tasks)!=4:raise ValueError('Diagnostic scenario selection differs')
    stage='thermal_smoke_v2' if args.smoke else 'thermal_replay_v2'
    if args.smoke:tasks=[dict(tasks[1],steps=48)]
    if args.worker is not None:
        worker(tasks[args.worker],stage);return
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'protocol.json'
    definition=dict(tasks=[t for t in manifest['stages']['training'] if t['building']=='building_train_8' and t['weather'] in ('denver_6','phoenix_4')],
        manifest_sha256=r.digest(ROOT/'manifest.json'),observer_sha256=r.digest(__file__),
        selection='Post-outcome: the two training scenarios with worse monthly mean comfort.',
        budget='48-step instrumented V12 smoke; then four full exact replays. No tuning or state intervention yet.',
        aim='Measure airflow/SAT commands and allocation decisions, air/mass thermal state, PI/hold history before morning failures; choose matched-state intervention protocol after diagnostic review.',
        caveat='Public observations alone drive unchanged policies. Telemetry reads simulator truth offline; no causal attribution from temporal correlation.')
    if plan.exists() and json.loads(plan.read_text())!=definition:raise ValueError('Diagnostic plan/source changed')
    if not plan.exists():r.write(plan,definition)
    for i,task in enumerate(tasks):
        audit=OUT/stage/(r.job_key(task)+'.audit.json')
        if audit.exists():
            d=json.loads(audit.read_text());telemetry=OUT/stage/(r.job_key(task)+'.telemetry.jsonl')
            if d['task']!=task or d['telemetry_sha256']!=r.digest(telemetry):raise ValueError('Diagnostic evidence changed')
            continue
        r.write(OUT/'status.json',dict(status='running',stage=stage,completed=i,total=len(tasks),task=task,updated_at=time.time()))
        with (OUT/(stage+'_'+str(i)+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(i)]+(['--smoke'] if args.smoke else []),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    r.write(OUT/'status.json',dict(status='complete_verified',stage=stage,completed=len(tasks),total=len(tasks),updated_at=time.time()))


if __name__=='__main__':main()

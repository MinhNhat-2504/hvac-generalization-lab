"""Common-state projection x reserve factorial; selected prior mornings, not a new cohort."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

CASES={'singapore':('building_9002','singapore_2','2023-03-20'),
       'atlanta':('building_9001','atlanta_4','2023-06-01')}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();repo=Path(__file__).resolve().parents[2];os.chdir(repo)
    sys.path[:0]=[str(repo),str(Path(__file__).resolve().parent)]
    import numpy as np
    import psutil
    from paper_robustness_tools import set_factorial,interaction,PhysicalAllocationAudit
    from probe_paper_branches import numba_numpy_state
    from smart_buildings import evaluate as ev
    from hvaclab.pipeline_entry import register
    from hvaclab.registry import _VARIANTS
    from hvaclab.zone_reserve_policy import ZoneReservePolicy
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    root=args.output.resolve()
    if not root.is_relative_to(repo/'experiments/runs'):raise ValueError('output outside run root')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():raise ValueError('preserve original results')
    def write(name,data):(root/name).write_text(json.dumps(data,indent=2)+'\n')
    if psutil.virtual_memory().available<1.75*2**30:
        raise RuntimeError('insufficient memory for expanded branch worker')
    frozen=json.loads(Path('experiments/runs/paper_confirmation_20261106/protocol.json').read_text())['source_sha256']
    if any(sha(n)!=h for n,h in frozen.items()):raise ValueError('scientific source changed')
    plan=json.loads(args.plan.read_text());selected=plan['factorial_cases'][args.case]
    for name,h in plan['code_sha256'].items():
        if sha(repo/name)!=h:raise ValueError('locked diagnostic code changed: '+name)
    if sha(__file__)!=plan['factorial_worker_sha256']:raise ValueError('expanded worker changed')
    if sha(repo/'experiments/runs/paper_confirmation_20261106/cohort.json')!=plan['cohort_sha256']:raise ValueError('original cohort changed')
    for name,h in plan['cohort_input_sha256'].items():
        if sha(repo/name)!=h:raise ValueError('original generated input changed: '+name)
    b,w,day=selected['building'],selected['weather'],selected['date']
    epoch=selected['branch_epoch'];warmup=selected['branch_step']
    expected_morning=selected['reference_morning_comfort']
    reference_sha=selected['reference_sha256'];trace_sha=None
    if sha(repo/selected['reference_result_path'])!=reference_sha:raise ValueError('reference record changed')
    if not isinstance(warmup,int) or not 1<=warmup<=8640-144:raise ValueError('invalid branch step')
    horizon=144
    protocol=dict(case=b+'/'+w,date=day,branch_step=warmup,branch_epoch=epoch,horizon=horizon,
        selection=plan['factorial_selection'],selection_plan_sha256=sha(args.plan),selected_outcome=selected['outcome'],factorial=True,
        warmup_policy='reserve20',arms=['sham','p0r0','p0r1','p1r0','p1r1'],
        intervention='Persistent projection/reserve flags only; PI/hold/plant/projection history retained at branch. Effects conditional on unchanged reserve20 warmup.',
        script_sha256=sha(__file__),reference_sha256=reference_sha,trace_sha256=trace_sha,
        preserved_frozen_source_sha256=frozen,scope='Selected original192 mornings conditioned on reserve20 warmup; persistent projection/reserve factorial, not memory reset or independent validation.')
    write('protocol.json',protocol)
    register();path=(repo/selected['scenario_dir']).resolve()
    if not path.is_relative_to(repo/'smart_buildings'):raise ValueError('scenario outside simulator tree')
    env=ev.load_hybrid_environment(path/'config.gin');meta=ev.create_building_meta_data(env,path)
    policy=ZoneReservePolicy(meta,env.action_spec(),**_VARIANTS['damper12_mid'][1],flow_equivalent=True,
        cooling_lift=True,project_lift=True,comfort_guard=False,reserve_fraction=.2)
    obs,_=env.reset();started=time.monotonic()
    # RewardInfo uses the simulator clock after env.step() advances it.
    start_epoch=env.current_simulation_timestamp.value/1e9
    if start_epoch+(warmup+1)*300!=epoch:raise ValueError('warmup does not lead to selected reward epoch')
    for i in range(warmup):
        action=ev.validate_action(policy.get_action(obs),env.action_spec());obs,_,end,trunc,_=env.step(action)
        if end or trunc:raise ValueError('unexpected warmup end')
        if (i+1)%144==0:print('WARMUP',i+1,'/',warmup,flush=True)
    if env.current_simulation_timestamp.value/1e9+300!=epoch:raise ValueError('pre-branch simulator clock differs')
    py_state=random.getstate();np_state=np.random.get_state();compiled=numba_numpy_state()
    initial=dict(integral=dict(policy._zone_integral),signed_pi=dict(policy._zone_u),hold=list(policy._hold_left),
        held_action=list(policy._held_action),projection_history=dict(policy._previous_lift_temperatures))
    write('branch_controller_state.json',initial)
    def clone():
        factor=env.building.simulator._solver._factorization
        e,p,o=copy.deepcopy((env,policy,obs),{id(factor):factor} if factor is not None else {})
        for x,y in ((env.building.simulator.building.temp,e.building.simulator.building.temp),
                    (env.building.simulator._solver._mass_temp,e.building.simulator._solver._mass_temp)):
            if np.shares_memory(x,y) or not np.array_equal(x,y):raise ValueError('plant copy not independent/equal')
        if p._zone_integral is policy._zone_integral or p._hold_left is policy._hold_left or p._previous_lift_temperatures is policy._previous_lift_temperatures:
            raise ValueError('controller history is aliased')
        return e,p,o
    audits={};activity={}
    def run(label,projection=1,reserve=1):
        e,p,o=clone();set_factorial(p,projection,reserve)
        audit=PhysicalAllocationAudit(e);before=p.hold_report()
        random.setstate(py_state);np.random.set_state(np_state);numba_numpy_state(compiled)
        rows=[]
        for i in range(horizon):
            action=ev.validate_action(p.get_action(o),e.action_spec());audit.capture(p)
            o,reward,end,trunc,_=e.step(action);audit.observe(p)
            info,response=e.get_reward_info_and_response();sim=e.building.simulator
            when=info.start_timestamp.seconds+info.start_timestamp.nanos/1e9
            if when!=epoch+i*300:raise ValueError(f'branch clock differs: observed={when}, expected={epoch+i*300}, arm={label}, step={i}')
            rows.append(dict(step=i,epoch=when,reward=float(reward),comfort=-.6*float(response.normalized_productivity_regret),
                energy=.2*float(response.normalized_energy_cost),carbon=.2*float(response.normalized_carbon_emission),
                action={k:np.asarray(v).tolist() for k,v in action.items()},
                obs_sha256=hashlib.sha256(np.asarray(o).tobytes()).hexdigest(),
                grid_sha256=hashlib.sha256(sim.building.temp.tobytes()).hexdigest(),
                wall_sha256=hashlib.sha256(sim._solver._mass_temp.tobytes()).hexdigest(),
                integral=dict(p._zone_integral),hold=list(p._hold_left),
                projection_enabled=p.project_lift,reserve_fraction=p.reserve_fraction))
            if end or trunc:raise ValueError('unexpected continuation end')
        audits[label]=audit.report;after=p.hold_report()
        activity[label]={k:after.get(k,0)-before.get(k,0) for k in ('lift_handler_steps','reserve_zone_steps','projected_zone_steps')}
        write(label+'.json',rows);del audit,e,p,o;gc.collect();print('ARM_COMPLETE',label,flush=True);return rows
    sham=run('sham');control=run('p1r1')
    if sham!=control:
        write('result.json',dict(status='sham_replay_failed',no_intervention_run=True));raise ValueError('identity gate failed')
    first=np.mean([x['comfort'] for x in control[:24]])
    if not np.isclose(first,expected_morning,rtol=0,atol=1e-9):
        write('result.json',dict(status='development_reference_mismatch',no_intervention_run=True,observed=first));raise ValueError('reference mismatch')
    arms={'p1r1':control}
    for name,projection,reserve in (('p0r0',0,0),('p0r1',0,1),('p1r0',1,0)):
        arms[name]=run(name,projection,reserve)
    metrics={name:dict(morning_comfort=float(np.mean([x['comfort'] for x in rows[:24]])),
        loss_12h=-float(np.mean([x['reward'] for x in rows])),comfort_12h=float(np.mean([x['comfort'] for x in rows])),
        first_different_action=next((i for i,(a,c) in enumerate(zip(rows,control)) if a['action']!=c['action']),None)) for name,rows in arms.items()}
    factorial_interaction={metric:interaction({a:m[metric] for a,m in metrics.items()}) for metric in ('morning_comfort','loss_12h','comfort_12h')}
    if any(sha(n)!=h for n,h in frozen.items()):raise ValueError('scientific source changed')
    write('result.json',dict(status='matched_state_factorial_verified',protocol_sha256=sha(root/'protocol.json'),
        sham_exact_steps=horizon,reference_morning_reproduced=True,metrics=metrics,
        factorial_interaction=factorial_interaction,physical_audit=audits,activity=activity,seconds=time.monotonic()-started,
        intervention_scope=protocol['scope'],notebook_exported=False))
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()

"""Full-episode A/B plus read-only device accounting; fresh process per job."""
import argparse,csv,hashlib,importlib.util,json,os,random,sys,time
from pathlib import Path
import numpy as np
from round2_energy_policy import make_policy
REPO=Path(__file__).resolve().parents[2];ROOT=REPO/'experiments/round2/baselines_20261202_v2';OUT=REPO/'experiments/round2/energy_campaign_20261205'
COMPONENTS=('fan','cooling','pump','boiler_gas','boiler_electric')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def key(t):return t['group']+'__'+t['building']+'__'+t['weather']+'__'+t['arm']
def worker(task_path):
    task=read(task_path);steps=task['steps'];assert steps in (48,8640)
    destination=OUT/'jobs'/key(task);result=destination.with_suffix('.json');trace=destination.with_suffix('.csv');tmp=destination.with_suffix('.csv.tmp')
    if result.exists():verify(task);return
    plan=read(OUT/'plan.json');assert sha(ROOT/'manifest.json')==plan['manifest_sha256'] and sha(ROOT/'policies/V12.py')==plan['policy_sha256']
    assert sha(REPO/'reports/scripts/round2_energy_policy.py')==plan['candidate_source_sha256']
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    from numba import njit
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils as conv
    assert Path(ev.__file__).resolve().is_relative_to(ROOT/'smart_buildings')
    @njit
    def seed(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    folder=ROOT/task['scenarios']/task['building']/task['weather'];env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();base=load('energy_frozen_V12',ROOT/'policies/V12.py');policy=make_policy(base.FinalPolicy)(meta,spec,task['arm'])
    # Side-by-side command parity in integration only; no controller duplication inlongruns.
    shadow=base.FinalPolicy(meta,spec) if task['arm']=='V12' and steps==48 else None
    obs,_=env.reset();rf=env.reward_function;electric=rf._electricity_energy_cost;gas=rf._natural_gas_energy_cost
    cached=ROOT/'results/training'/(task['building']+'__'+task['weather']+'__V12.csv');cachedrows=[]
    if task['arm']=='V12' and cached.exists():
        with cached.open() as f:cachedrows=list(csv.DictReader(f))
    sums=dict(loss=0.,comfort=0.,energy=0.,carbon=0.);by={};tariffs={};start=time.monotonic();control=0.;totaloccupancy=0.
    columns=['step','epoch','reward','comfort','energy','carbon','occupancy','comfort_mode','hour','fan_on','pump_on','changed']
    columns += [c+'_'+unit for c in COMPONENTS for unit in ('kwh','cost_usd','carbon_kg','weighted_energy','weighted_carbon')]
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for i in range(steps):
            tick=time.perf_counter();a=policy.get_action(obs)
            if shadow is not None:
                b=shadow.get_action(obs);assert all(np.array_equal(a[k],b[k]) for k in a),'Baselineactionparity'
            validated=ev.validate_action(a,spec);assert all(np.array_equal(a[k],validated[k]) for k in a),'Actionclipped'
            for k,v in a.items():assert np.isfinite(v).all() and np.all(v>=spec[k].low) and np.all(v<=spec[k].high)
            control+=time.perf_counter()-tick;mode=int(float(obs[policy.comfort_now_idx])>.5)
            changed_before=policy.changed_steps
            obs,reward,end,trunc,_=env.step(a);assert not(end or trunc) or i+1==steps
            info,response=env.get_reward_info_and_response();epoch=info.start_timestamp.seconds+info.start_timestamp.nanos/1e9
            row=dict(step=i,epoch=epoch,reward=float(reward),comfort=-.6*float(response.normalized_productivity_regret),energy=.2*float(response.normalized_energy_cost),carbon=.2*float(response.normalized_carbon_emission),occupancy=float(response.total_occupancy),comfort_mode=mode,fan_on=int(sum(a['discrete_action'][:-1])),pump_on=int(a['discrete_action'][-1]),changed=changed_before)
            assert abs(-row['reward']-sum(row[n] for n in ('comfort','energy','carbon')))<=1e-7+1e-5*abs(row['reward'])
            if cachedrows and i<len(cachedrows):
                for n in ('epoch','reward','comfort','energy','carbon','occupancy'):assert np.isclose(row[n],float(cachedrows[i][n]),rtol=1e-6,atol=1e-9),f'Cachedbaselineparity:{n}:{i}'
            ts=conv.proto_to_pandas_timestamp(info.start_timestamp);te=conv.proto_to_pandas_timestamp(info.end_timestamp);dt=(te-ts).total_seconds();assert dt==300;row['hour']=int(ts.hour)
            power=dict(fan=sum(t.blower_electrical_energy_rate for t in info.air_handler_reward_infos.values()),cooling=sum(abs(t.air_conditioning_electrical_energy_rate) for t in info.air_handler_reward_infos.values()),pump=sum(t.pump_electrical_energy_rate for t in info.boiler_reward_infos.values())+sum(abs(t.pump_electrical_energy_rate) for t in info.heat_pump_reward_infos.values()),boiler_gas=sum(t.natural_gas_heating_energy_rate for t in info.boiler_reward_infos.values()),boiler_electric=sum(abs(t.electricity_heating_energy_rate) for t in info.heat_pump_reward_infos.values()))
            denomE=electric.cost(ts,te,rf._max_electricity_rate)+gas.cost(ts,te,rf._max_natural_gas_rate);denomC=electric.carbon(ts,te,rf._max_electricity_rate)+gas.carbon(ts,te,rf._max_natural_gas_rate)
            tariffs[str(ts.dayofweek)+':'+str(ts.hour)+':'+str(ts.month)]=dict(electric_usd_per_kwh=electric.cost(ts,te,12000.),electric_kg_per_kwh=electric.carbon(ts,te,12000.),gas_usd_per_kwh=gas.cost(ts,te,12000.),gas_kg_per_kwh=gas.carbon(ts,te,12000.))
            for c,w in power.items():
                assert np.isfinite(w) and w>=0
                costmodel=gas if c=='boiler_gas' else electric;cost=costmodel.cost(ts,te,w);carbon=costmodel.carbon(ts,te,w)
                vals=dict(kwh=w*dt/3.6e6,cost_usd=cost,carbon_kg=carbon,weighted_energy=.2*cost/denomE if denomE else 0.,weighted_carbon=.2*carbon/denomC if denomC else 0.)
                for unit,value in vals.items():row[c+'_'+unit]=value
            for unit,total in [('weighted_energy',row['energy']),('weighted_carbon',row['carbon'])]:assert np.isclose(sum(row[c+'_'+unit] for c in COMPONENTS),total,rtol=2e-6,atol=1e-9),'Componentaccounting'
            for n in sums:sums[n]+=(-float(reward) if n=='loss' else row[n])
            bucket=('occupied' if row['occupancy']>0 else 'empty')+':'+str(ts.hour);z=by.setdefault(bucket,dict(steps=0,loss=0.,comfort=0.,energy=0.,carbon=0.,**{c+'_'+u:0. for c in COMPONENTS for u in ('kwh','cost_usd','carbon_kg','weighted_energy','weighted_carbon')}));z['steps']+=1;z['loss']-=float(reward)
            for n in z:
                if n not in ('steps','loss'):z[n]+=row[n]
            totaloccupancy+=row['occupancy'];writer.writerow(row)
            if (i+1)%288==0:print('FULL_EPISODE',key(task),i+1,'/',steps,flush=True)
    tmp.replace(trace)
    write(result,dict(status='complete_verified',task=task,steps=steps,means={k:v/steps for k,v in sums.items()},seconds=time.monotonic()-start,controller_seconds=control,trace_sha256=sha(trace),cached_reference_steps_checked=min(steps,len(cachedrows)),by_occupancy_hour=by,tariffs=tariffs,timezone=meta['time_zone'],naive_clock=env.current_simulation_timestamp.tzinfo is None,policy_counts=dict(changed_steps=policy.changed_steps,offhour_handler_steps=policy.offhour_steps,pump_off_steps=policy.pump_off_steps),totaloccupancy=totaloccupancy))
    verify(task);print('ENERGY_JOB_COMPLETE',key(task),flush=True)
def verify(t):
    p=OUT/'jobs'/key(t);d=read(p.with_suffix('.json'));assert d['status']=='complete_verified' and d['task']==t and sha(p.with_suffix('.csv'))==d['trace_sha256']
    with p.with_suffix('.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==t['steps']==d['steps']
    for row in rows:
        assert all(np.isfinite(float(v)) for v in row.values())
        assert abs(-float(row['reward'])-sum(float(row[n]) for n in ('comfort','energy','carbon')))<=1e-7+1e-5*abs(float(row['reward']))
        for unit,n in (('weighted_energy','energy'),('weighted_carbon','carbon')):assert np.isclose(sum(float(row[c+'_'+unit]) for c in COMPONENTS),float(row[n]),rtol=2e-6,atol=1e-9)
    for k in ('comfort','energy','carbon'):assert np.isclose(np.mean([float(r[k]) for r in rows]),d['means'][k],rtol=1e-12)
    assert np.isclose(np.mean([-float(r['reward']) for r in rows]),d['means']['loss'],rtol=1e-12)
    assert all(float(rows[i]['epoch'])-float(rows[i-1]['epoch'])==300 for i in range(1,len(rows)))
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args();worker(Path(a.task).resolve())

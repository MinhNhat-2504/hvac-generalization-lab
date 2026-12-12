"""Read-only delivered-flow and hot/cold regret audit of exact saved branches.

Private simulator telemetry is used only by this offline observer, never by a
controller. Original source, traces and policies remain unchanged.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
SOURCE=REPO/'experiments/round2/analysis/hot_room_flow'
OUT=REPO/'experiments/round2/analysis/delivered_flow'
ARMS=('control','disabled','occupied_hot','prestart_hot')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def comfort_sides(zones,rf,dt):
    """Exact additive decomposition using the configured reward implementation."""
    occupancy=sum(float(z.average_occupancy) for z in zones.values())
    denominator=(rf._max_productivity_personhour_usd-rf._min_productivity_personhour_usd)*occupancy*dt/3600
    totals={'cold':0.,'hot':0.};rooms={}
    for key,z in zones.items():
        t=float(z.zone_air_temperature);low=float(z.heating_setpoint_temperature);high=float(z.cooling_setpoint_temperature)
        if low>high:raise ValueError('Inverted reward band')
        side='cold' if t<low else ('hot' if t>high else 'inside')
        actual=rf._get_zone_productivity_reward(low,high,t,dt,float(z.average_occupancy))
        potential=rf._max_productivity_personhour_usd*float(z.average_occupancy)*dt/3600
        cost=.6*(potential-actual)/denominator if denominator else 0.
        if side!='inside':totals[side]+=cost
        elif abs(cost)>1e-12:raise ValueError('Nonzero inside-band loss')
        rooms[str(key)]=dict(temperature_K=t,lower_K=low,upper_K=high,occupancy=float(z.average_occupancy),side=side,comfort_cost=cost,flow_m3s=float(z.air_flow_rate))
    return totals,rooms


def flow_audit(expected,unrestricted,delivered,ratio,damper,maxflow):
    # The 1e-5 numerical floor in VAV demand is NOT physical delivery when
    # the solver skips a fully closed damper or an unavailable fan.
    thermal=delivered if damper>0 and maxflow>0 else 0.
    if not math.isclose(delivered,unrestricted*ratio,rel_tol=1e-10,abs_tol=1e-12):raise ValueError('VAV flow ratio does not close')
    return dict(public_predicted_m3s=expected,unrestricted_m3s=unrestricted,
                delivered_property_m3s=delivered,thermal_delivered_m3s=thermal,
                capacity_ratio=ratio,public_minus_thermal_m3s=expected-thermal)


def worker(index,smoke=False):
    sys.path.insert(0,str(REPO/'reports/scripts'))
    import run_round2_hot_room_flow as base
    original_plan=json.loads((SOURCE/'protocol.json').read_text())
    if base.make_plan()!=original_plan:raise ValueError('Original locked policy/runner changed')
    base.OUT=OUT
    case=original_plan['cases'][index]
    source=SOURCE/(case['weather']+'__'+case['day']+'.json')
    if smoke:source=SOURCE/'smoke.json'
    reference=json.loads(source.read_text());case=reference['case']
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import constants
    original_load=ev.load_hybrid_environment;original_module=base.load_module
    context={};counter=0;observed=[];patched=[];solver_patch=[]
    def module(name,path):
        m=original_module(name,path)
        if name.startswith('branch_'):
            previous=m.FinalPolicy.get_action
            def action(self,obs):
                value=previous(self,obs);context['policy']=self;context['obs']=obs.copy();return value
            m.FinalPolicy.get_action=action
        return m
    def load(*a,**k):
        env=original_load(*a,**k);cls=type(env)
        sim=env.building.simulator
        if not solver_patch:
            sc=type(sim);fd=sc.finite_differences_timestep
            def solve(self,*a,**k):
                # Copy the exact airflow conductance and supply-temperature
                # vectors entering the solver, without modifying them.
                if k.get('air_side_conductance') is not None:
                    context['air_side']={vid:(float(g),float(t)) for vid,g,t in zip(self._coupled_vavs,k['air_side_conductance'],k['supply_temperature'])}
                return fd(self,*a,**k)
            sc.finite_differences_timestep=solve;solver_patch.append((sc,fd))
        if not patched:
            original_step=cls.step
            def step(self,action):
                nonlocal counter
                # Warmups finish just before the first reference continuation.
                clock=self.current_simulation_timestamp.value/1e9
                capture=clock>=reference['arms']['control']['rows'][0][0]-300
                p=context.get('policy');obs=context.get('obs');predictions={}
                if capture:
                    for h,c in enumerate(p.ahu_controllers):
                        binding=p._lift_bindings[h]
                        if binding is None:continue
                        _,_,qi=binding
                        pressure=p.native_pressure(h,float(action['continuous_action'][c['pressure_idx']]))
                        for (v,ti,ai),q in zip(c['zones'],qi):
                            damper=max(p.damper_floor,(float(action['continuous_action'][ai['supply_air_damper_percentage_command']])+1)/2)
                            predictions[v]=dict(flow=damper*float(obs[q])*math.sqrt(max(0,pressure)/p.flow_design_pressure_pa),
                                received_K=float(p._denormalize_zone_temp(obs[ti])))
                value=original_step(self,action)
                if capture:
                    arm_index,position=divmod(counter,case['steps'])
                    if arm_index>=len(ARMS):raise ValueError('Unexpected observed step')
                    sim=self.building.simulator;info=self.building.reward_info
                    response=self.reward_function.compute_reward(info)
                    dt=(info.end_timestamp.seconds-info.start_timestamp.seconds)+(info.end_timestamp.nanos-info.start_timestamp.nanos)/1e9
                    sides,rooms=comfort_sides(info.zone_reward_infos,self.reward_function,dt)
                    expected=-.6*float(response.normalized_productivity_regret)
                    if not math.isclose(sum(sides.values()),expected,rel_tol=1e-6,abs_tol=1e-8):raise ValueError('Hot/cold regret closure failed')
                    flows={}
                    for key,v in sim.hvac.vavs.items():
                        vid=v.device_id();model=predictions.get(vid)
                        if model is None:raise ValueError('Unmapped VAV '+str(vid))
                        f=flow_audit(model['flow'],float(v.unrestricted_flow_rate_demand),float(v.flow_rate_demand),float(v.supply_air_flow_ratio),float(v.damper_setting),float(v.max_air_flow_rate))
                        conductance,supply=context['air_side'][key]
                        solver_flow=conductance/(constants.AIR_DENSITY*constants.AIR_HEAT_CAPACITY)
                        if not math.isclose(solver_flow,f['thermal_delivered_m3s'],rel_tol=1e-10,abs_tol=1e-12):raise ValueError('Solver airflow differs from audited VAV delivery')
                        f.update(solver_delivered_m3s=solver_flow,solver_supply_K=supply)
                        f.update(ahu=v.air_handler.device_id(),damper=float(v.damper_setting),max_flow_m3s=float(v.max_air_flow_rate),pressure_Pa=float(v.air_handler.supply_air_static_pressure_sensor),
                                 sat_sensor_K=float(v.air_handler.supply_air_temperature_sensor),received_K=model['received_K'],zones=list(sim.hvac.get_zones_for_vav(vid)))
                        flows[vid]=f
                    observed.append(dict(arm=ARMS[arm_index],step=position,pre_epoch=clock,reward_epoch=float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),
                        comfort=expected,comfort_sides=sides,rooms=rooms,vavs=flows))
                    counter+=1
                return value
            cls.step=step;patched.append((cls,original_step))
        return env
    ev.load_hybrid_environment=load;base.load_module=module
    try:base.worker(case,smoke)
    finally:
        ev.load_hybrid_environment=original_load
        for cls,method in patched:cls.step=method
        for cls,method in solver_patch:cls.finite_differences_timestep=method
    replay=json.loads((OUT/('smoke.json' if smoke else case['weather']+'__'+case['day']+'.json')).read_text())
    for arm in ARMS:
        for field in ('rows','fingerprints'):
            if replay['arms'][arm][field]!=reference['arms'][arm][field]:raise ValueError('Observer changed '+arm+'/'+field)
        records=[x for x in observed if x['arm']==arm]
        if len(records)!=case['steps']:raise ValueError('Incomplete observation')
        for x,row in zip(records,reference['arms'][arm]['rows']):
            if x['reward_epoch']!=row[0] or not math.isclose(x['comfort'],row[2],abs_tol=1e-10):raise ValueError('Telemetry misaligned')
    target=OUT/('smoke.telemetry.json' if smoke else case['weather']+'__'+case['day']+'.telemetry.json')
    write(target,dict(status='exact_replay_verified',case=case,source_result_sha256=sha(source),records=observed))
    print('DELIVERY_OBSERVER_EXACT',case['weather'],case['day'],len(observed),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:
        root=REPO/'experiments/round2/baselines_20261202_v2';sys.path.insert(0,str(root));os.chdir(root);worker(args.worker,args.smoke);return
    protocol=SOURCE/'protocol.json';target=OUT/'protocol.json'
    if target.exists() and target.read_bytes()!=protocol.read_bytes():raise ValueError('Original protocol changed')
    if not target.exists():target.write_bytes(protocol.read_bytes())
    definition=dict(observer_sha256=sha(__file__),original_protocol_sha256=sha(protocol),
        scope='Offline actual simulator flow and additive reward-side diagnostics. Not physical building measurements, independent validation, or controller changes.',
        budget='Replay four saved cases and all four arms exactly, with one worker. No new parameter search.')
    lock=OUT/'observer_protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=definition:raise ValueError('Observer source changed after lock')
    write(lock,definition)
    if args.smoke:
        write(OUT/'status.json',dict(status='running',stage='smoke',completed=0,total=1,updated_at=time.time()))
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','0','--smoke'],check=True)
        return
    if not (OUT/'smoke.telemetry.json').exists():raise ValueError('Run smoke first')
    for i,case in enumerate(json.loads(protocol.read_text())['cases']):
        telemetry=OUT/(case['weather']+'__'+case['day']+'.telemetry.json')
        if telemetry.exists():continue
        write(OUT/'status.json',dict(status='running',completed=i,total=4,case=case,updated_at=time.time()))
        with (OUT/(str(i)+'.log')).open('a') as log:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT,check=True)
    write(OUT/'status.json',dict(status='complete_verified',completed=4,total=4,updated_at=time.time()))


if __name__=='__main__':main()

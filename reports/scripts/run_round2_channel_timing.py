"""Read-only channel provenance audit; intercept existing calls, never resample occupancy."""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from run_round2_room_dynamics import REPO, ROOT, CASES, sha, write, load_module

OUT = REPO / 'experiments/round2/analysis/channel_timing'
FIRST, LAST, STEPS = 840, 881, 882


def occupancy_groups(events):
    groups = {}
    for event in events:
        key = (event['caller'], event['start'], event['end'])
        zones = groups.setdefault(key, {})
        zone, value = event['zone'], event['value']
        if zone in zones and zones[zone] != value:
            raise ValueError('Repeated occupancy query changed value')
        zones[zone] = value
    return [dict(caller=k[0], start=k[1], end=k[2], total=sum(v.values()),
                 zones=len(v)) for k, v in groups.items()]


def plan():
    return dict(cases=CASES, steps=STEPS, trace_indices=[FIRST,LAST], seed=20261202,
        manifest_sha256=sha(ROOT/'manifest.json'),
        sources={n:sha(REPO/'reports/scripts'/n) for n in
                 ('run_round2_channel_timing.py','test_round2_channel_timing.py','round2_room_dynamics.py')},
        method='Intercept existing occupancy/weather/observation calls and copy returned values only. No extra occupancy calls, future inputs to control, controller modifications, state edits or parameter fitting.',
        checks='Every V12 scalar row must exactly replay frozen CSV; next received VAV temperature must match pre-step physical area-weighted temperature within1e-4K. Repeated occupancy values must match within each caller/interval/zone. Four fixed exposed arrival prefixes; descriptive timing evidence only, no new efficacy gate or notebook.')


def worker(index):
    import numpy as np
    from numba import njit
    from round2_room_dynamics import PublicRoomFeatures
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    frozen=load_module('channel_frozen_check',ROOT/'run_round2_baselines.py');frozen.check(ROOT)
    @njit
    def seed_numba(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed_numba(20261202)
    building,weather=CASES[index];key=building+'__'+weather
    folder=ROOT/'smart_buildings/training_scenarios'/building/weather
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
    base=load_module('channel_V12',ROOT/'policies/V12.py').FinalPolicy(meta,spec)
    extract=PublicRoomFeatures(base);sim=env.building.simulator
    occupancy=env.building.occupancy
    occupancy_call=occupancy.average_zone_occupancy
    weather_call=sim._weather_controller.get_current_temp
    observation_call=env.building.request_observations
    state={'index':-1,'occupancy':[],'weather':[],'sensors':[]}
    def capture_occupancy(zone,start,end):
        caller=sys._getframe(1).f_code.co_name
        value=occupancy_call(zone,start,end)
        if FIRST<=state['index']<=LAST:
            state['occupancy'].append(dict(caller=caller,zone=str(zone),start=str(start),end=str(end),value=float(value)))
        return value
    def capture_weather(timestamp):
        caller=sys._getframe(1).f_code.co_name;value=weather_call(timestamp)
        if FIRST<=state['index']<=LAST:
            state['weather'].append(dict(caller=caller,timestamp=str(timestamp),value=float(value)))
        return value
    def capture_observations(request):
        response=observation_call(request)
        if FIRST<=state['index']<=LAST:
            for r in response.single_observation_responses:
                q=r.single_observation_request
                if r.observation_valid and ('temperature' in q.measurement_name):
                    state['sensors'].append(dict(device=q.device_id,measurement=q.measurement_name,
                        epoch=float(r.timestamp.seconds+r.timestamp.nanos/1e9),value=float(r.continuous_value)))
        return response
    occupancy.average_zone_occupancy=capture_occupancy
    sim._weather_controller.get_current_temp=capture_weather
    env.building.request_observations=capture_observations
    obs,_=env.reset()
    with (ROOT/'results/training'/f'{key}__V12.csv').open() as f:
        original=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
    def physical():
        temps=sim.building.get_zone_average_temps();rooms=sim.building.room_dict;out=[]
        for vid,_,_,_ in extract.zones:
            zones=[z for z in sim.hvac.get_zones_for_vav(vid) if z in temps]
            out.append(sum(temps[z]*len(rooms[z]) for z in zones)/sum(len(rooms[z]) for z in zones))
        return np.asarray(out)
    frames=[];lagmax=0.;started=time.monotonic()
    for i in range(STEPS):
        state.update(index=i,occupancy=[],weather=[],sensors=[])
        before=physical();received=extract.temperatures(obs)
        before_water=float(sim.hvac.hot_water_system.supply_water_temperature_sensor)
        before_time=str(sim.current_timestamp);context=extract.context(obs)
        action=ev.validate_action(base.get_action(obs),spec)
        nextobs,reward,end,trunc,_=env.step(action)
        if end or trunc:raise ValueError('Unexpected end')
        info,r=env.get_reward_info_and_response()
        row=[float(info.start_timestamp.seconds+info.start_timestamp.nanos/1e9),float(reward),
             -.6*float(r.normalized_productivity_regret),.2*float(r.normalized_energy_cost),
             .2*float(r.normalized_carbon_emission),float(r.total_occupancy)]
        if row!=original[i]:raise ValueError(f'Instrumented scalar replay changed at {i}')
        target=extract.temperatures(nextobs);lag=float(np.max(abs(target-before)));lagmax=max(lagmax,lag)
        if lag>1e-4:raise ValueError('Temperature provenance changed')
        if FIRST<=i<=LAST:
            after=physical()
            frames.append(dict(index=i,before_time=before_time,after_time=str(sim.current_timestamp),
                received_occupants=context['occupants'],next_received_occupants=float(nextobs[base.occupancy_idx]),
                reward_occupants=row[5],reward_epoch=row[0],
                received_temperature=received.tolist(),physical_before=before.tolist(),
                next_received_temperature=target.tolist(),physical_after=after.tolist(),
                received_outside=[h['outside'] for h in context['handlers']],
                received_water=context['water'],water_before=before_water,
                water_after=float(sim.hvac.hot_water_system.supply_water_temperature_sensor),
                action={k:v.tolist() for k,v in action.items()},
                occupancy=occupancy_groups(state['occupancy']),weather=state['weather'],sensors=state['sensors']))
        obs=nextobs
        if (i+1)%288==0:print('CHANNEL_HEARTBEAT',key,i+1,'/',STEPS,flush=True)
    write(OUT/(key+'.json'),dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),
        building=building,weather=weather,steps=STEPS,exact_scalar_steps=STEPS,
        sensor_age_max_error_K=lagmax,occupancy_normalization_constant=env.occupancy_normalization_constant,
        private_occupancy_normalization_constant=getattr(env,'_occupancy_normalization_constant',None),
        occupant_sensible_heat_w=sim._occupant_sensible_heat_w,frames=frames,
        original_csv_sha256=sha(ROOT/'results/training'/f'{key}__V12.csv'),seconds=time.monotonic()-started))
    print('CHANNEL_AUDIT_COMPLETE',key,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json';locked=plan()
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(locked)):raise ValueError('Locked channel audit changed')
    if not path.exists():write(path,locked)
    if a.worker is not None:worker(a.worker);return
    for i,case in enumerate(CASES):
        key='__'.join(case);result=OUT/(key+'.json')
        if result.exists():
            if json.loads(result.read_text())['protocol_sha256']!=sha(path):raise ValueError('Stale audit')
            continue
        with (OUT/(key+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Channel audit failed: '+key)
    print('ALL_CHANNEL_AUDITS_COMPLETE',flush=True)


if __name__=='__main__':main()

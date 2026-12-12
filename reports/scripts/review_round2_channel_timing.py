"""Verify saved channel traces and describe arrival alignment without fitting."""
import json
from datetime import datetime
from run_round2_channel_timing import OUT, CASES, ROOT, REPO, STEPS, FIRST, LAST, plan, sha, write


def main():
    protocol=OUT/'protocol.json'
    if json.loads(protocol.read_text())!=json.loads(json.dumps(plan())):raise ValueError('Audit source/protocol changed')
    cases=[];inputs={}
    for case in CASES:
        key='__'.join(case);path=OUT/(key+'.json');d=json.loads(path.read_text());inputs[key]=sha(path)
        if d['status']!='complete_verified' or d['protocol_sha256']!=sha(protocol) or d['exact_scalar_steps']!=STEPS:raise ValueError('Incomplete trace')
        if d['original_csv_sha256']!=sha(ROOT/'results/training'/f'{key}__V12.csv'):raise ValueError('Reference changed')
        frames=d['frames']
        if [f['index'] for f in frames]!=list(range(FIRST,LAST+1)):raise ValueError('Missing frames')
        previous_reward=None;max_lag_error=0.;water_error=0.;outside_error=0.;weather_offsets=set();series=[]
        for f in frames:
            groups={g['caller']:g for g in f['occupancy']}
            if len(groups)!=len(f['occupancy']):raise ValueError('Unexpected multiple intervals per caller')
            physical=groups['execute_step_sim'];public=groups['num_occupants'];reward=groups['_get_zone_reward_info']
            if physical['start']!=f['before_time'] or physical['end']!=f['after_time']:raise ValueError('Physical occupancy time differs')
            if public['start']!=physical['start'] or public['end']!=physical['end'] or public['total']!=physical['total']:raise ValueError('Public and heat occupancy disagree')
            if reward['start']!=f['after_time'] or (datetime.fromisoformat(reward['end'])-datetime.fromisoformat(reward['start'])).total_seconds()!=300:raise ValueError('Reward interval differs')
            if abs(reward['total']-f['reward_occupants'])>1e-6:raise ValueError('Reward count mismatch')
            c=d['occupancy_normalization_constant']
            if abs((int(public['total'])-c)/(c+1)-f['next_received_occupants'])>1e-6:raise ValueError('Public normalization differs')
            if previous_reward is not None and previous_reward!=physical['total']:raise ValueError('Heat occupancy differs from prior reward interval')
            previous_reward=reward['total']
            max_lag_error=max(max_lag_error,max(abs(a-b) for a,b in zip(f['next_received_temperature'],f['physical_before'])))
            water_error=max(water_error,abs(f['received_water']-f['water_before']))
            used=[w for w in f['weather'] if w['caller']=='execute_step_sim']
            if len(used)!=1 or used[0]['timestamp']!=f['before_time']:raise ValueError('Missing physical weather query')
            outside_error=max(outside_error,max(abs(v-used[0]['value']) for v in f['received_outside']))
            for sensor in f['sensors']:
                if 'outside_air_temperature_sensor' in sensor['measurement']:
                    weather_offsets.add(sensor['epoch']-f['reward_epoch'])
            series.append(dict(index=f['index'],time=f['before_time'],public=f['received_occupants'],
                physical_occupants=physical['total'],next_public=f['next_received_occupants'],reward=f['reward_occupants'],
                people_heat_w=physical['total']*d['occupant_sensible_heat_w']))
        if max_lag_error>1e-4 or water_error>5e-5 or outside_error>5e-5:raise ValueError('Channel identity failed')
        if weather_offsets!={0.}:raise ValueError('Outside sensor clock differs')
        byindex={f['index']:f for f in frames};origin=byindex[865]
        age=[a-b for a,b in zip(origin['physical_before'],origin['received_temperature'])]
        cases.append(dict(case=key,exact_scalar_steps=STEPS,sensor_age_max_error_K=max_lag_error,
            water_current_max_error_K=water_error,outside_sensor_clock_offset_seconds=sorted(weather_offsets),
            outside_current_max_error_K=outside_error,
            occupancy_normalization_constant=d['occupancy_normalization_constant'],
            private_occupancy_normalization_constant=d['private_occupancy_normalization_constant'],
            first_positive_public_index=next(f['index'] for f in frames if f['received_occupants']>0),
            checkpoint_public=origin['received_occupants'],checkpoint_heat_occupants=next(s['physical_occupants'] for s in series if s['index']==865),
            checkpoint_reward=origin['reward_occupants'],public_after30min=byindex[871]['received_occupants'],
            actual_30min_person_steps=sum(s['physical_occupants'] for s in series if 865<=s['index']<=870),
            held_public_30min_person_steps=6*origin['received_occupants'],
            current_state_mean_warming_K=sum(age)/len(age),current_state_min_warming_K=min(age),current_state_max_warming_K=max(age),
            arrival_series=[s for s in series if 860<=s['index']<=873]))
    review=dict(status='complete_verified',protocol_sha256=sha(protocol),source_sha256=sha(__file__),inputs_sha256=inputs,
        cases=cases,scope='Exposed read-only diagnostic, not a forecast/controller improvement or independent cohort.',
        findings=['Received room temperatures at clock t are pre-step t-300s states.',
            'Received headcount at clock t describes [t-300,t); physical people heat for the next step uses [t,t+300).',
            'Reward at clock t uses [t,t+300), whereas the just-completed physical step used [t-300,t). Reward occupancy is not the physical load of the completed step.',
            'Outside sensor queries the current observation clock; supply water matches current boiler state, not one-step-old room-temperature cache.',
            'Future occupancy sampling is diagnostic-only and must never become a controller input. No cause of thermal forecast error is isolated by alignment alone.'])
    write(OUT/'verified_review.json',review)
    print(json.dumps(review,indent=2))


if __name__=='__main__':main()

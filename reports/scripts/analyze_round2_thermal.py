"""Descriptive, post-outcome temporal contrasts of exact diagnostic replays."""
import ast
import csv
from datetime import datetime,timezone
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re
import statistics as st

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
DIAG=REPO/'experiments/round2/analysis/thermal_diagnostic_v2'


def mean(values):
    return st.mean(values) if values else None


def difference(a,b,field):
    keys=sorted(set(a[field])&set(b[field]))
    keys=[k for k in keys if k.startswith('room_')]
    ds={k:b[field][k]-a[field][k] for k in keys}
    return dict(mean=mean(list(ds.values())),max=max(ds.values()),min=min(ds.values()),rooms=ds)


def snapshot(rows,epoch):
    epochs=[r['epoch'] for r in rows]
    i=bisect_right(epochs,epoch)-1
    if i<0 or epoch-epochs[i]>3600:
        return None
    return rows[i]


def action_bindings(config):
    text=config.read_text(encoding='utf-8')
    match=re.search(r'HybridActionEnvironment.device_action_tuples\s*=\s*(\[.*?\])',text,re.S)
    fields=ast.literal_eval(match.group(1))
    continuous=[field for _,field in fields if not field.endswith('supervisor_run_command')]
    discrete=[field for _,field in fields if field.endswith('supervisor_run_command')]
    temp=[i for i,n in enumerate(continuous) if n.endswith('supply_air_temperature_setpoint')]
    pressure=[i for i,n in enumerate(continuous) if n.endswith('supply_air_static_pressure_setpoint')]
    run=[i for i,n in enumerate(discrete) if n.startswith('ahu_')]
    def bounds(prefix):
        lo=float(re.search(re.escape(prefix)+r'/set_action_normalization_constants.min_native_value\s*=\s*([\d.]+)',text).group(1))
        hi=float(re.search(re.escape(prefix)+r'/set_action_normalization_constants.max_native_value\s*=\s*([\d.]+)',text).group(1))
        return lo,hi
    return dict(temp=temp,pressure=pressure,run=run,sat_bounds=bounds('supply_air_temperature_setpoint'),pressure_bounds=bounds('static_pressure_setpoint'))


def controls(a,b,bindings):
    def native(v,bounds):return bounds[0]+(v+1)/2*(bounds[1]-bounds[0])
    active=[i for i,idx in enumerate(bindings['run']) if a['discrete_action'][idx] and b['discrete_action'][idx]]
    return dict(sat_delta_K=mean([native(b['continuous_action'][bindings['temp'][i]],bindings['sat_bounds'])-native(a['continuous_action'][bindings['temp'][i]],bindings['sat_bounds']) for i in active]),
                pressure_delta_Pa=mean([native(b['continuous_action'][bindings['pressure'][i]],bindings['pressure_bounds'])-native(a['continuous_action'][bindings['pressure'][i]],bindings['pressure_bounds']) for i in active]),
                ahu_run_mismatches=sum(a['discrete_action'][i]!=b['discrete_action'][i] for i in bindings['run']),
                hold_max_abs_difference=max([abs(x-y) for x,y in zip(a['hold_left'],b['hold_left'])],default=0),
                pi_max_abs_difference=max([abs(b['zone_integral'].get(k,0)-a['zone_integral'].get(k,0)) for k in set(a['zone_integral'])|set(b['zone_integral'])],default=0))


def main():
    review=json.loads((REPO/'experiments/round2/analysis/training_review/review.json').read_text())
    output=[]
    for weather in ('denver_6','phoenix_4'):
        traces={}
        for policy in ('V10','V12'):
            key=f'building_train_8__{weather}__{policy}'
            audit=json.loads((DIAG/'thermal_replay_v2'/(key+'.audit.json')).read_text())
            path=DIAG/'thermal_replay_v2'/(key+'.telemetry.jsonl')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=audit['telemetry_sha256'] or audit['status']!='exact_replay_verified':raise ValueError('Replay telemetry integrity differs')
            traces[policy]=[json.loads(x) for x in path.read_text().splitlines()]
        a,b=traces['V10'],traces['V12']
        if [x['epoch'] for x in a]!=[x['epoch'] for x in b]:raise ValueError('Sampling differs')
        bindings=action_bindings(ROOT/'smart_buildings/training_scenarios/building_train_8'/weather/'config.gin')
        first={}
        for x,y in zip(a,b):
            checks=dict(action=x['continuous_action']!=y['continuous_action'] or x['discrete_action']!=y['discrete_action'],
                        air=any(abs(y['zone_air_K'][k]-v)>1e-7 for k,v in x['zone_air_K'].items()),
                        mass=any(abs(y['zone_mass_K'][k]-v)>1e-7 for k,v in x['zone_mass_K'].items()))
            for key,value in checks.items():
                if value and key not in first:first[key]=x['clock']
        case=next(x for x in review['pairs'] if x['building']=='building_train_8' and x['weather']==weather)
        with (ROOT/'results/training'/f'building_train_8__{weather}__V10.csv').open() as f:
            scalar=list(csv.DictReader(f))
        offsets={float(scalar[x['step']]['epoch'])-x['epoch'] for x in a}
        if offsets!={300.0}:raise ValueError('Reward/physical clock alignment differs')
        events=[]
        for morning in case['mornings']:
            # The first-occupied epoch is taken from the original scalar trace,
            # never inferred from the hourly diagnostic sampling.
            reward_start=next(float(x['epoch']) for x in scalar if datetime.fromtimestamp(float(x['epoch']),timezone.utc).date().isoformat()==morning['day'] and float(x['occupancy'])>0)
            # Reward records are labelled 300s after pre-step physical state.
            # Align arrival to the action/state producing the first occupied row.
            start=reward_start-300
            points={}
            for label,hours in (('previous_evening',-14),('prearrival_6h',-6),('prearrival_2h',-2),('arrival',0),('after_1h',1)):
                x,y=(snapshot(traces[p],start+hours*3600) for p in ('V10','V12'))
                if x is None or y is None:continue
                points[label]=dict(clock=x['clock'],sample_lag_s=start+hours*3600-x['epoch'],air=difference(x,y,'zone_air_K'),mass=difference(x,y,'zone_mass_K'),controls=controls(x,y,bindings))
            window=[(x,y) for x,y in zip(a,b) if start-7200<=x['epoch']<start+7200]
            allocations=[v for _,y in window for v in y['allocations'].values()]
            events.append(dict(**morning,anchor_epoch=start,reward_anchor_epoch=reward_start,points=points,
                               sampled_allocation_events=len(allocations),
                               allocation_flow_ratio_to_own_nominal=mean([sum(v['realized_flows'])/sum(v['old_flows']) for v in allocations]),
                               allocation_sat_change_K=mean([v['new_supply']-v['old_supply'] for v in allocations])))
        output.append(dict(weather=weather,first_sampled_divergence=first,events=events))
    result=dict(scope='Post-hoc temporal association on two exposed failure-selected scenarios, not a causal state intervention.',
                phase_definition='Physical pre-step time for first positive-occupancy reward row (reward label minus300s, checked against telemetry step indices). previous_evening is arrival-14h, not a fixed civil hour.',cases=output)
    path=DIAG/'timeline_review.json';path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for c in output:
        print('CASE',c['weather'],'FIRST',c['first_sampled_divergence'])
        for e in c['events']:
            if e['failed']:
                print('FAIL',e['day'],'LOSS_DELTA',round(e['delta'],7),'POINTS',[(k,round(v['air']['mean'],4),round(v['mass']['mean'],4),round(v['air']['max'],4),v['controls']) for k,v in e['points'].items()],'ALLOC',e['sampled_allocation_events'],e['allocation_flow_ratio_to_own_nominal'])


if __name__=='__main__':main()

"""Audit and summarize exact observer replays; descriptive, selected cases only."""
import hashlib
import json
import math
from pathlib import Path
import statistics as st

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'experiments/round2/analysis/delivered_flow'
SOURCE=REPO/'experiments/round2/analysis/hot_room_flow'
ARMS=('control','disabled','occupied_hot','prestart_hot')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values,q):
    if not values:return None
    values=sorted(values);at=(len(values)-1)*q;lo=math.floor(at);hi=math.ceil(at)
    return values[lo]+(values[hi]-values[lo])*(at-lo)


def describe(records):
    morning=records[144:];active=[];allflows=[]
    for r in records:
        for v in r['vavs'].values():
            allflows.append(v)
            if v['pressure_Pa']>0 and v['public_predicted_m3s']>1e-6:active.append(v)
    relative=[(v['solver_delivered_m3s']-v['public_predicted_m3s'])/v['public_predicted_m3s'] for v in active]
    sensor_gap=[v['solver_supply_K']-v['sat_sensor_K'] for v in allflows if v['pressure_Pa']>0]
    top={z:st.mean(r['rooms'][z]['comfort_cost'] for r in morning) for z in morning[0]['rooms']}
    room_vavs={}
    for room in top:
        vids=[key for key,v in morning[0]['vavs'].items() if room in v['zones']]
        room_vavs[room]={key:dict(mean_m3s=st.mean(r['vavs'][key]['solver_delivered_m3s'] for r in morning),
            arrival_m3s=morning[0]['vavs'][key]['solver_delivered_m3s'],
            arrival_supply_K=morning[0]['vavs'][key]['solver_supply_K'],
            zero_flow_steps=sum(r['vavs'][key]['solver_delivered_m3s']==0 for r in morning),
            mean_active_supply_K=st.mean(v['solver_supply_K'] for r in morning for k,v in r['vavs'].items() if k==key and v['pressure_Pa']>0)
                if any(r['vavs'][key]['pressure_Pa']>0 for r in morning) else None) for key in vids}
    return dict(morning_loss=st.mean(r['comfort'] for r in morning),
        morning_time_bins={name:dict(mean_loss=st.mean(r['comfort'] for r in morning[lo:hi]),
            contribution_to_morning_mean=sum(r['comfort'] for r in morning[lo:hi])/24)
            for name,lo,hi in (('0-10min',0,2),('10-30min',2,6),('30-120min',6,24))},
        morning_cold=st.mean(r['comfort_sides']['cold'] for r in morning),morning_hot=st.mean(r['comfort_sides']['hot'] for r in morning),
        rooms_morning=top,room_serving_vav_morning=room_vavs,flow=dict(active_samples=len(active),capped_samples=sum(v['capacity_ratio']<1-1e-8 for v in active),
            max_open_fan_formula_error_including_off_m3s=max(abs(v['public_minus_thermal_m3s']) for v in allflows),
            max_active_public_error_m3s=max(abs(v['public_minus_thermal_m3s']) for v in active) if active else None,
            active_relative_error_p50=percentile(relative,.5),active_relative_error_p95=percentile(relative,.95),
            active_relative_error_min=min(relative) if relative else None,active_relative_error_max=max(relative) if relative else None,
            max_sensor_vs_solver_supply_gap_K=max(map(abs,sensor_gap)) if sensor_gap else None,
            solver_zero_despite_positive_property=sum(v['solver_delivered_m3s']==0 and v['delivered_property_m3s']>0 for v in allflows)))


def plot_cases(cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,4,figsize=(15,8),sharex=True)
    colors={'control':'#222222','occupied_hot':'#d95f02','prestart_hot':'#1b9e77'}
    for col,c in enumerate(cases):
        name=c['case']['weather']+'__'+c['case']['day']
        data=json.loads((OUT/(name+'.telemetry.json')).read_text())
        deltas={room:max(c['arms'][a]['rooms_morning'][room]-base for a in ARMS[2:]) for room,base in c['arms']['control']['rooms_morning'].items()}
        target=max(deltas,key=lambda r:(deltas[r],c['arms']['control']['rooms_morning'][r]))
        for arm in ('control','occupied_hot','prestart_hot'):
            rows=[r for r in data['records'] if r['arm']==arm][120:]
            x=[(r['step']-144)*5/60 for r in rows]
            axes[0,col].plot(x,[r['rooms'][target]['temperature_K']-273.15 for r in rows],label=arm,color=colors[arm])
            # A serving VAV may supply several rooms; this is its total flow,
            # explicitly not an area-allocated room flow.
            vid=next(v for v,item in rows[0]['vavs'].items() if target in item['zones'])
            axes[1,col].plot(x,[r['vavs'][vid]['solver_delivered_m3s'] for r in rows],color=colors[arm])
            axes[2,col].plot(x,[r['vavs'][vid]['solver_supply_K']-273.15 if r['vavs'][vid]['pressure_Pa']>0 else float('nan') for r in rows],color=colors[arm])
        axes[0,col].plot(x,[r['rooms'][target]['upper_K']-273.15 for r in rows],'--',color='#888888',label='Reward band')
        axes[0,col].plot(x,[r['rooms'][target]['lower_K']-273.15 for r in rows],'--',color='#888888')
        axes[0,col].set_title(c['case']['weather']+' '+c['case']['day']+'\n'+target+' (post-hoc)')
        for row in (0,1,2):axes[row,col].axvline(0,color='#777777',ls=':');axes[row,col].grid(alpha=.2)
        axes[2,col].set_xlabel('Hours from first occupancy')
    axes[0,0].set_ylabel('Zone temperature\n(C)');axes[1,0].set_ylabel('Serving VAV flow\n(m3/s)')
    axes[2,0].set_ylabel('Solver supply\ntemperature (C)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4)
    fig.suptitle('Exact selected-case replays: temperatures and delivered airflow\nRoom chosen by largest morning loss increase; exposed diagnostics, not independent validation',fontsize=11)
    fig.tight_layout(rect=(0,.07,1,.90))
    fig.savefig(OUT/'temperature_flow_diagnostic.png',dpi=160);fig.savefig(OUT/'temperature_flow_diagnostic.pdf');plt.close(fig)


def main():
    lock=json.loads((OUT/'observer_protocol.json').read_text())
    if sha(REPO/'reports/scripts/diagnose_round2_delivered_flow.py')!=lock['observer_sha256']:raise ValueError('Observer changed')
    if sha(SOURCE/'protocol.json')!=lock['original_protocol_sha256']:raise ValueError('Source protocol changed')
    cases=[];hashes={}
    for case in json.loads((SOURCE/'protocol.json').read_text())['cases']:
        name=case['weather']+'__'+case['day']
        path=OUT/(name+'.telemetry.json');d=json.loads(path.read_text());hashes[path.name]=sha(path)
        source=SOURCE/(name+'.json');saved=json.loads(source.read_text());replay=json.loads((OUT/(name+'.json')).read_text())
        if d['status']!='exact_replay_verified' or d['case']!=case or sha(source)!=d['source_result_sha256']:raise ValueError('Unverified telemetry')
        arms={}
        for arm in ARMS:
            for field in ('rows','fingerprints'):
                if saved['arms'][arm][field]!=replay['arms'][arm][field]:raise ValueError('Replay changed trajectory')
            records=[r for r in d['records'] if r['arm']==arm]
            if len(records)!=168:raise ValueError('Incomplete arm')
            for i,(r,row) in enumerate(zip(records,saved['arms'][arm]['rows'])):
                if r['step']!=i or r['reward_epoch']!=row[0]:raise ValueError('Clock mismatch')
                if not math.isclose(r['comfort'],row[2],abs_tol=1e-10) or not math.isclose(sum(r['comfort_sides'].values()),row[2],abs_tol=1e-8):raise ValueError('Comfort split failed')
                for v in r['vavs'].values():
                    if not all(math.isfinite(v[k]) for k in ('solver_delivered_m3s','public_predicted_m3s','solver_supply_K')):raise ValueError('Nonfinite flow')
                    if not math.isclose(v['solver_delivered_m3s'],v['thermal_delivered_m3s'],abs_tol=1e-12):raise ValueError('Solver flow closure failed')
            arms[arm]=describe(records)
        control=[{k:v for k,v in r.items() if k!='arm'} for r in d['records'] if r['arm']=='control']
        disabled=[{k:v for k,v in r.items() if k!='arm'} for r in d['records'] if r['arm']=='disabled']
        if control!=disabled:raise ValueError('Observer disabled/control telemetry differs')
        contrasts={}
        for arm in ARMS[2:]:
            room_delta={z:arms[arm]['rooms_morning'][z]-v for z,v in arms['control']['rooms_morning'].items()}
            contrasts[arm]=dict(cold_delta=arms[arm]['morning_cold']-arms['control']['morning_cold'],
                hot_delta=arms[arm]['morning_hot']-arms['control']['morning_hot'],
                largest_room_regressions=sorted(room_delta.items(),key=lambda x:x[1],reverse=True)[:5])
        cases.append(dict(case=case,arms=arms,contrasts=contrasts))
    report=dict(status='complete_verified',telemetry_sha256=hashes,cases=cases,
        scope='Read-only replay on four reused dates in one building. Exact original scalar/action/observation/thermal parity. Actual means simulated solver input, not measured physical building flow. Hot/cold attribution is descriptive, not causal mediation.',
        notebook_exported=False)
    (OUT/'verified_review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# Delivered flow and hot/cold comfort audit','',report['scope'],'',
           '| Case | Arm | AM cold loss | AM hot loss | Cold delta | Hot delta | Capped / active samples |',
           '|---|---|---:|---:|---:|---:|---:|']
    for c in cases:
        for arm in ('control','occupied_hot','prestart_hot'):
            v=c['arms'][arm];delta=c['contrasts'].get(arm,{'cold_delta':0,'hot_delta':0});f=v['flow']
            lines.append(f"| {c['case']['weather']} {c['case']['day']} | {arm} | {v['morning_cold']:.8f} | {v['morning_hot']:.8f} | {delta['cold_delta']:+.8f} | {delta['hot_delta']:+.8f} | {f['capped_samples']} / {f['active_samples']} |")
    flow_stats=[a['flow'] for c in cases for k,a in c['arms'].items() if k!='disabled']
    lines+=['',f"Across control and both active modes: {sum(f['active_samples'] for f in flow_stats):,} fan-on VAV-step samples; {sum(f['capped_samples'] for f in flow_stats)} capacity-capped samples; maximum absolute public-equation versus solver-flow error {max(f['max_active_public_error_m3s'] for f in flow_stats):.8g} m3/s.",
            f"Maximum setpoint-sensor versus solver air-side supply discrepancy: {max(f['max_sensor_vs_solver_supply_gap_K'] for f in flow_stats):.5f} K. This occurs in Denver; the Phoenix replays have zero such discrepancy. The simulator exposes SAT setpoint as its temperature sensor, while the solver can receive colder mixed air. Reheat is modeled separately; this air-side supply is not a final post-reheat discharge measurement.",
            '','Both selected failed mornings have hot-side loss only. Phoenix June12 has both sides, and prestart feedback increases both. This decomposes the measured loss; it does not exclude earlier thermal or controller-history effects.','',
            'Losses are weighted reward contributions, not degrees Celsius. Flow samples span the full 14-hour continuation. The damper/pressure flow equation assumes an operating fan: assess prediction errors on fan-on samples; a nonzero raw equation with the fan off is not an airflow-delivery defect. Room and sensor timing must be respected; a post-step temperature is not a same-time replacement for the aged input reading.','',
            'The intervention preserves SAT relative to its own same-step parent action. It does not force future SAT/flow trajectories to match the unmodified control: later inherited decisions may diverge as observations change. Report these trajectories without claiming that a larger flow command guarantees more cumulative cooling.','',
            'All source results and observer-disabled trajectories are preserved. No new controller or submission notebook was created.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plot_cases(cases)
    print('\n'.join(lines))


if __name__=='__main__':main()

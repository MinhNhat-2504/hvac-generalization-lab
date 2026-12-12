"""Causal public-prefix projection; no branch outcomes or private telemetry."""
import numpy as np

FEATURES=('valve_mean','valve_std','valve_change','valve_zero_fraction','flow_proxy_mean','flow_proxy_std',
          'supply_proxy_change','water_sensor_change','received_temperature_change','pump_fraction','fan_command_fraction',
          'comfort_transitions','headcount_change','valve_total_variation')

def project(trace,state):
    origin=int(state['index']);target=int(state['target']);vav=state['vav'];meta=trace['public_metadata']
    if origin<36:raise ValueError('At least36past steps required')
    if trace['vavs'][target]!=vav:raise ValueError('Public target identity differs')
    room=vav.replace('VAV_','room_');ahus=sorted(meta['ahu_zone_assignments'],key=lambda n:int(n.split('_')[-1]))
    matches=[i for i,h in enumerate(ahus) if room in meta['ahu_zone_assignments'][h]]
    if len(matches)!=1:raise ValueError('Ambiguous public AHU assignment')
    fan_index=matches[0] # Frozen V12 _build_ahu_mapping run_discrete_idx = AHU position.
    rows=[]
    # Explicit whitelist. Do not inspect prefix next_received_* or any branch.
    for i in range(origin+1):
        r=trace['public_prefix'][i]
        if r['index']!=i:raise ValueError('Noncontiguous public history')
        raw=np.asarray(r['raw'][target],float);disc=r['command']['discrete_action']
        if len(raw)!=5 or not np.isfinite(raw).all():raise ValueError('Invalid public inputs')
        valve=(float(r['command']['continuous_action'][state['valve_index']])+1)/2
        if abs(valve-raw[1])>3e-8:raise ValueError('Valve history/action mismatch')
        if int(disc[-1])!=r['pump_on']:raise ValueError('Pump command mismatch')
        rows.append([i,*raw,float(r['received_temperature_K'][target]),float(r['headcount']),int(r['comfort_mode']),int(r['pump_on']),int(disc[fan_index])])
    a=np.asarray(rows,float)
    if not np.isfinite(a).all():raise ValueError('Nonfinite public history')
    return a

def summarize(a,steps):
    # Columns:index,qproxy,valve,supplyproxy,watersensor,pressurecommand,Treceived,people,comfort,pump,fancommand.
    if steps not in (6,12,36) or len(a)<=steps:raise ValueError('Unsupported history window')
    w=a[-steps-1:];v=w[:,2];q=w[:,1]
    return np.array([v.mean(),v.std(),v[-1]-v[0],np.mean(v==0),q.mean(),q.std(),w[-1,3]-w[0,3],w[-1,4]-w[0,4],w[-1,6]-w[0,6],w[:,9].mean(),w[:,10].mean(),np.sum(np.diff(w[:,8])!=0),w[-1,7]-w[0,7],np.sum(abs(np.diff(v)))],float)

def events(a):
    out=[];origin=int(a[-1,0])
    # Response increments use only observations already received by origin.
    # Action at t can affect the aged returned temperature at t+2.
    for t in range(max(1,origin-36),origin-1):
        dv=a[t,2]-a[t-1,2]
        if abs(dv)<=.01:continue
        out.append(dict(index=t,delta_valve=float(dv),direction='increase' if dv>0 else 'decrease',
            received_increment_before_K=float(a[t+1,6]-a[t,6]),received_increment_after_K=float(a[t+2,6]-a[t+1,6]),
            second_difference_K=float(a[t+2,6]-2*a[t+1,6]+a[t,6]),
            stable_mode_people=bool(np.ptp(a[t-1:t+2,8])==0 and np.ptp(a[t-1:t+2,7])==0),
            stable_pump_fan=bool(np.ptp(a[t-1:t+2,9])==0 and np.ptp(a[t-1:t+2,10])==0),
            supply_proxy_drift_K=float(a[t+1,3]-a[t-1,3]),water_sensor_drift_K=float(a[t+1,4]-a[t-1,4]),flow_proxy_drift=float(a[t+1,1]-a[t-1,1]),last_received_index=t+2))
    return out

"""Read-only physical meters and inherited controller-state observer; no feedback."""
import math
import numpy as np
from hvaclab.plant_runtime_telemetry import stage_taps, snapshot, metered_watts

ARMS=('V10','static','projection_only','reserve_only','full','request_pressure')

def make_controller(meta,spec,v10_params,arm,request_params=None):
    from smart_buildings import evaluate as ev
    from hvaclab.pipeline_entry import register
    from hvaclab.registry import resolve_policy, _VARIANTS
    from hvaclab.zone_reserve_policy import ZoneReservePolicy
    if arm not in ARMS:raise ValueError('unknown arm')
    register()
    if dict(_VARIANTS['damper12_mid'][1])!=v10_params:raise ValueError('V10 parameters differ')
    if arm=='V10':return ev.initialize_policy(resolve_policy('damper12_mid'),meta,spec)
    if arm=='request_pressure':
        from request_pressure_baseline import RequestPressureBaseline
        if request_params is None:raise ValueError('baseline parameters must be locked')
        return RequestPressureBaseline(meta,spec,**v10_params,**request_params)
    return ZoneReservePolicy(meta,spec,**v10_params,flow_equivalent=True,cooling_lift=True,
        project_lift=arm in ('projection_only','full'),comfort_guard=False,
        reserve_fraction=.2 if arm in ('reserve_only','full') else 0.)

def billed_watts(info):
    """Match scorer abs PER DEVICE; retain raw signed meters separately."""
    from smart_buildings.smart_control.reward.base_setpoint_energy_carbon_reward import BaseSetpointEnergyCarbonRewardFunction
    watts=dict(blower=sum(x.blower_electrical_energy_rate for x in info.air_handler_reward_infos.values()),
        cooling=sum(abs(x.air_conditioning_electrical_energy_rate) for x in info.air_handler_reward_infos.values()),
        pump=sum(x.pump_electrical_energy_rate for x in info.boiler_reward_infos.values())+sum(abs(x.pump_electrical_energy_rate) for x in info.heat_pump_reward_infos.values()),
        gas=sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values()),
        heatpump=sum(abs(x.electricity_heating_energy_rate) for x in info.heat_pump_reward_infos.values()))
    expected=BaseSetpointEnergyCarbonRewardFunction._sum_electricity_energy_rate(None,info)
    if not math.isclose(sum(watts[k] for k in ('blower','cooling','pump','heatpump')),float(expected),rel_tol=1e-12,abs_tol=1e-8):raise ValueError('electrical meter partition differs from scorer')
    return watts

class PhysicalMechanismObserver:
    """One observer per worker. Taps restore on report/close; never modify action."""
    def __init__(self,env,policy):
        self.env=env;self.policy=policy;self.series=[];self.pending=None
        hvac=env.building.simulator.hvac
        self.devices={d.device_id():d for d in getattr(hvac.air_handler,'ahus',[hvac.air_handler])}
        self.previous=[int(self.devices[c['ahu_id']].run_command) for c in policy.ahu_controllers]
        self.previous_pump=int(hvac.hot_water_system.run_command)
        self.context=stage_taps(lambda:policy);self.frame=self.context.__enter__();self.closed=False
    def capture(self,action,obs=None):
        if self.pending is not None:raise ValueError('unconsumed telemetry')
        p=self.policy;frame=self.frame;run=snapshot(p,action)['run']
        pump=int(action['discrete_action'][p.water_discrete_idx])
        if any(int(a)+int(b)+int(c)!=d for a,b,c,d in zip(frame['parent']['run'],frame['hold'],frame['heat_override'],run)):
            raise ValueError('run-reason partition differs')
        phase='unspecified'
        if obs is not None:
            if callable(getattr(p,'decision_phase',None)):phase=p.decision_phase(obs)
            elif not p._in_pi_window(obs):phase='offhours'
            elif float(obs[p.comfort_now_idx])<=.5:phase='prestart'
            else:phase='occupied' if float(obs[p.occupancy_idx])>0 else 'scheduled_empty'
        integral=list(getattr(p,'_zone_integral',{}).values())
        self.pending=dict(run=run,pump=pump,phase=phase,parent_run=list(frame['parent']['run']),
            hold=list(frame['hold']),heat_override=list(frame['heat_override']),
            refreshed=list(frame['refreshed']),new_hold=list(frame['new_hold']),hold_left=list(frame['hold_after']),
            starts=[int(a and not b) for a,b in zip(run,self.previous)],stops=[int(b and not a) for a,b in zip(run,self.previous)],
            pump_start=int(pump and not self.previous_pump),pump_stop=int(self.previous_pump and not pump),
            pi_integral_mean=float(np.mean(integral)) if integral else 0.,
            pi_integral_max_abs=float(max(map(abs,integral),default=0.)))
        self.previous=run.copy();self.previous_pump=pump
    def observe(self,info,response):
        if self.pending is None:raise ValueError('no command captured')
        p=self.policy;row=self.pending;hvac=self.env.building.simulator.hvac
        actual=[int(self.devices[c['ahu_id']].run_command) for c in p.ahu_controllers]
        if actual!=row['run'] or int(hvac.hot_water_system.run_command)!=row['pump']:raise ValueError('command/device mismatch')
        dt=info.end_timestamp.seconds-info.start_timestamp.seconds+(info.end_timestamp.nanos-info.start_timestamp.nanos)/1e9
        if dt!=300:raise ValueError('unexpected reward interval')
        raw_watts=metered_watts(info);watts=billed_watts(info)
        if any(not math.isfinite(v) or v<0 for v in watts.values()):raise ValueError('invalid scorer power')
        row.update(epoch=info.start_timestamp.seconds+info.start_timestamp.nanos/1e9,dt_seconds=dt,watts=watts,raw_signed_watts=raw_watts,
            occupied=bool(response.total_occupancy>0),weighted_energy=.2*float(response.normalized_energy_cost))
        self.series.append(row);self.pending=None
    def close(self):
        if not self.closed:self.context.__exit__(None,None,None);self.closed=True
    def report(self):
        self.close()
        return summarize_mechanism(self.series)

def summarize_mechanism(rows):
    if not rows:raise ValueError('empty telemetry')
    previous=None
    for r in rows:
        if r['dt_seconds']!=300 or not math.isfinite(r['epoch']):raise ValueError('invalid mechanism interval')
        if previous is not None and r['epoch']!=previous+300:raise ValueError('mechanism clock discontinuity')
        previous=r['epoch']
        if not math.isfinite(r['weighted_energy']) or r['weighted_energy']<0:raise ValueError('invalid weighted energy')
        if any(not math.isfinite(v) or v<0 for v in r['watts'].values()):raise ValueError('invalid metered power')
        n=len(r['run'])
        if any(len(r[k])!=n for k in ('parent_run','hold','heat_override','refreshed','new_hold','hold_left','starts','stops')):raise ValueError('mechanism handler shape differs')
        if any(int(a)+int(b)+int(c)!=d for a,b,c,d in zip(r['parent_run'],r['hold'],r['heat_override'],r['run'])):raise ValueError('run-reason partition differs')
    meters={k:sum(r['watts'][k]*r['dt_seconds']/3600 for r in rows) for k in ('blower','cooling','pump','gas','heatpump')}
    return dict(steps=len(rows),metered_Wh=meters,
        ahu_handler_hours=sum(sum(r['run'])*r['dt_seconds']/3600 for r in rows),
        pump_hours=sum(r['pump']*r['dt_seconds']/3600 for r in rows),
        hold_handler_hours=sum(sum(r['hold'])*r['dt_seconds']/3600 for r in rows),
        ahu_starts=sum(sum(r['starts']) for r in rows),ahu_stops=sum(sum(r['stops']) for r in rows),
        pump_starts=sum(r['pump_start'] for r in rows),hold_refreshes=sum(sum(r['refreshed']) for r in rows),
        new_hold_episodes=sum(sum(r['new_hold']) for r in rows),
        weighted_energy_sum=sum(r['weighted_energy'] for r in rows),
        semantics='Scorer-billed W (absolute cooling/heating per device) integrated over reward intervals; raw signed meter sums retained separately. Electricity partition checked against scorer each step; gas is upstream boiler input, not separately metered room reheat. No power feedback to controller; no tariff-normalized cost-to-Wh equivalence.')

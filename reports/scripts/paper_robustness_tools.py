"""Observation-only latency and diagnostic helpers outside frozen simulator code."""
from collections import deque
import copy
import math
import numpy as np

class TemperatureDelay:
    """Delay only zone air-temperature channels; startup repeats first reading."""
    def __init__(self,indices,steps):
        if isinstance(steps,bool) or not isinstance(steps,int) or steps not in (0,1,2):raise ValueError('additional delay must be0/1/2steps')
        indices=list(indices)
        if not indices or any(isinstance(i,bool) or not isinstance(i,int) or i<0 for i in indices):raise ValueError('invalid zone-temperature indices')
        self.indices=sorted(set(indices));self.steps=steps
        self.reset()

    def reset(self):
        self.history=deque(maxlen=self.steps+1);self.calls=0

    def apply(self,observation):
        raw=np.asarray(observation)
        if raw.ndim!=1 or max(self.indices)>=len(raw):raise ValueError('observation shape differs')
        values=np.array(raw[self.indices],copy=True)
        if not np.all(np.isfinite(values)):raise ValueError('nonfinite zone temperature')
        self.history.append(values);out=np.array(raw,copy=True)
        out[self.indices]=self.history[0];self.calls+=1
        return out

def temperature_indices(policy):
    return sorted({int(i) for c in policy.ahu_controllers for _,i,_ in c['zones']})

def set_factorial(policy,projection,reserve):
    """Persistent component flags only; do not reset any controller/plant memory."""
    if projection not in (0,1) or reserve not in (0,1):raise ValueError('binary factorial flags required')
    policy.project_lift=bool(projection);policy.reserve_fraction=.2 if reserve else 0.

def interaction(values):
    if set(values)!={'p0r0','p0r1','p1r0','p1r1'}:raise ValueError('incomplete factorial')
    return values['p1r1']-values['p1r0']-values['p0r1']+values['p0r0']

def tail_metrics(values):
    data=np.asarray(values,dtype=float)
    if data.ndim!=1 or not len(data) or not np.all(np.isfinite(data)):raise ValueError('nonfinite/empty occupied tail')
    count=max(1,math.ceil(.05*len(data)))
    return dict(occupied_steps=len(data),p95=float(np.quantile(data,.95)),
                worst5_mean=float(np.sort(data)[-count:].mean()),worst5_steps=count)

def full_tasks(buildings):
    if len(buildings)!=4 or len(set(buildings))!=4:raise ValueError('four unique buildings required')
    stress=[dict(kind='stress',building=b,weather=w,policy=a,delay_steps=d,steps=8640)
        for b in buildings for w in ('atlanta_4','singapore_2') for d in (0,1,2) for a in ('V10','reserve20')]
    trade=[dict(kind='tradeoff',building=b,weather=w,policy=a,delay_steps=0,steps=8640)
        for b in buildings for w in ('atlanta_4','singapore_2') for a in ('reserve00','reserve05','reserve10')]
    return stress,trade

def policy_beta(name):
    values={'reserve00':0.,'reserve05':.05,'reserve10':.10,'reserve20':.20}
    if name not in values:raise ValueError('unknown reserve policy')
    return values[name]

class PhysicalAllocationAudit:
    """Observe realized actuator physics; never return truth to the controller."""
    def __init__(self,env):
        self.boxes={v.device_id():v for v in env.building.simulator.hvac.vavs.values()}
        self.supplies={};self.allocations={}
        self.report=dict(checked_zone_steps=0,max_relative_actual_flow_error=0.,max_relative_cooling_error=0.,max_supply_error_K=0.)
        for v,box in self.boxes.items():
            compute=box.compute_reheat_energy_rate
            def tap(supply,water,_compute=compute,_v=v):
                self.supplies.setdefault(_v,float(supply));return _compute(supply,water)
            box.compute_reheat_energy_rate=tap

    def capture(self,policy):
        self.supplies.clear();self.allocations=copy.deepcopy(getattr(policy,'last_allocations',{}))

    def observe(self,policy):
        for ahu,a in self.allocations.items():
            c=next(c for c in policy.ahu_controllers if c['ahu_id']==ahu)
            for j,(v,_,_) in enumerate(c['zones']):
                box=self.boxes[v];actual=float(box.flow_rate_demand);requested=a['requested_flows'][j]
                m=a.get('target_cooling_multiplier',[1.]*len(c['zones']))[j];t=a['planning_temperature'][j]
                before=a['old_flows'][j]*(t-a['old_supply'])*m;after=actual*(t-a['new_supply'])
                if abs(box._max_air_flow_static_pressure-policy.flow_design_pressure_pa)>1e-8 or abs(box._min_damper_setting-policy.damper_floor)>1e-8:raise ValueError('physical flow law differs')
                if not 1<=m<=1.2+1e-12 or requested<=0 or before<=0 or not all(math.isfinite(x) for x in (actual,requested,before,after,self.supplies.get(v,float('nan')))):raise ValueError('invalid physical target')
                self.report['checked_zone_steps']+=1
                for k,value in [('max_relative_actual_flow_error',abs(actual/requested-1)),('max_relative_cooling_error',abs(after/before-1)),('max_supply_error_K',abs(self.supplies[v]-a['new_supply']))]:
                    self.report[k]=max(self.report[k],value)
        validate_physics(self.report)

def validate_physics(audit):
    for key,limit in [('max_relative_actual_flow_error',2e-6),('max_relative_cooling_error',2e-6),('max_supply_error_K',.01)]:
        if not math.isfinite(audit[key]) or not 0<=audit[key]<=limit:raise ValueError('physical audit failed '+key)

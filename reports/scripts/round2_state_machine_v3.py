"""V3 recovery experiment. Frozen V2 remains untouched; optional causal off-hours fallback."""
ENABLE_FALLBACK = False

import numpy as np
class SafetyFallbackTracker:
    """Prototype only. Inspect own past safety actions, latch AFTER first window closes."""
    def __init__(self):self.reset()
    def reset(self):self.window=None;self.steps=0;self.safety=0;self.seen=set();self.fallback=False;self.receipts=[]
    def observe(self,hour,weekday,people,comfort_mode,safety_on):
        kind=None
        if people<=0 and not comfort_mode:kind='weekend' if weekday>=5 else ('night' if hour>=18 or hour<6 else None)
        if kind!=self.window:
            if self.window is not None and self.window not in self.seen:
                minimum=144 if self.window=='weekend' else 48
                eligible=self.steps>=minimum;trigger=eligible and self.safety>=24 and self.safety/self.steps>=.25
                self.fallback |= trigger;self.receipts.append(dict(window=self.window,steps=self.steps,safety_steps=self.safety,eligible=eligible,trigger=trigger))
                if eligible:self.seen.add(self.window)
            self.window=kind;self.steps=self.safety=0
        if kind is not None and kind not in self.seen:self.steps+=1;self.safety+=int(bool(safety_on))
        return self.fallback

def make_policy(parent):
    class GoalCore(parent):
        def _in_pi_window(self,obs):return True
        def _target_band(self,obs):return self._comfort_band
    class Policy:
        def __init__(self,metadata,spec,arm='combined'):
            if arm not in ('V12','combined'):raise ValueError(arm)
            self.metadata=metadata;self.spec=spec;self.parent=parent;self.arm=arm;self.reset()
        def reset(self):
            self.core=self.parent(self.metadata,self.spec);self.comfort_now_idx=self.core.comfort_now_idx;self.occupancy_idx=self.core.occupancy_idx
            self.mode=None;self.safety={};self.safety_ticks={};self.safety_cores={};self.recovery=None;self.ready_step=None
            self.lead_steps=36;self.step=0;self.transitions=self.resets=self.safety_starts=0
            self.changed_steps=self.offhour_steps=self.pump_off_steps=0
            self.counts={k:0 for k in ('OFF','WEEKEND','RECOVERY','OCCUPIED')};self.lead_updates=[];self.tracker=SafetyFallbackTracker();self.fallback_core=None;self.ready_count=0;self.recovery_history=[];self.cap_stalls=0
        def goal_core(self,band):
            p=GoalCore(self.metadata,self.spec);p._comfort_band=tuple(band);p.comfort_temp_window=tuple(band);p.eco_temp_window=tuple(band);return p
        def blank(self):return {k:np.full(s.shape,-1 if k=='continuous_action' else 0,dtype=s.dtype) for k,s in self.spec.items()}
        def gap(self,obs):
            lo,hi=self.core._comfort_band;ts=[self.core._denormalize_zone_temp(obs[i]) for c in self.core.ahu_controllers for _,i,_ in c['zones']]
            return max([lo-t for t in ts]+[t-hi for t in ts]+[0.])
        def temperatures(self,obs):
            return np.array([self.core._denormalize_zone_temp(obs[i]) for c in self.core.ahu_controllers for _,i,_ in c['zones']])
        def recovery_gap(self,obs):
            lo,hi=self.core._comfort_band;t=self.temperatures(obs)
            margin=min(.5,(hi-lo)/4)
            return float(np.quantile(np.maximum.reduce([lo+margin-t,t-(hi-margin),np.zeros_like(t)]),.9))
        def update_lead(self,obs):
            old=self.lead_steps;miss=self.recovery_gap(obs)>.2;reason='unchanged'
            recent=self.recovery_history[-12:]
            stalled=len(recent)==12 and recent[0][0]-recent[-1][0]<.05 and sum(x[1] for x in recent)>=11
            if miss:
                if old>=60 and stalled:
                    self.cap_stalls+=1
                    if self.cap_stalls>=2:self.lead_steps=max(12,old-3);self.cap_stalls=0;reason='two_capped_stalled_arrivals_reduce_bounded'
                    else:reason='capped_stall_first_observation'
                else:self.lead_steps=min(60,old+6);self.cap_stalls=0;reason='late_increase'
            else:
                self.cap_stalls=0
                if self.ready_step is not None and self.step-self.ready_step>=12:self.lead_steps=max(12,old-3);reason='sustained_early_ready'
            self.lead_updates.append(dict(step=self.step,old=old,new=self.lead_steps,missed=bool(miss),reason=reason,stalled=bool(stalled)))
        def heating_preference(self,action,p,obs):
            lo,hi=p._comfort_band;cont=action['continuous_action'];disc=action['discrete_action']
            for c in p.ahu_controllers:
                ts=[p._denormalize_zone_temp(obs[i]) for _,i,_ in c['zones']]
                if disc[c['run_discrete_idx']] and max([lo-t for t in ts]+[0.])>max([t-hi for t in ts]+[0.]):
                    cont[c['temp_idx']]=np.float32(1.)
                    if c['pressure_idx'] is not None:cont[c['pressure_idx']]=np.float32(-1.)
            return action
        def get_action(self,obs):
            if self.arm=='V12':return self.core.get_action(obs)
            c=self.core;h,d=c._get_hour_and_day(obs);lo,hi=c._comfort_band
            occupied=float(obs[self.comfort_now_idx])>.5 or float(obs[self.occupancy_idx])>0
            mode='OCCUPIED' if occupied else ('RECOVERY' if c._steps_until_window(h,d)<=self.lead_steps else ('WEEKEND' if d>=5 else 'OFF'))
            if mode!=self.mode:
                previous=self.mode;self.transitions+=1
                if mode=='RECOVERY':
                    ts=self.temperatures(obs);cold=max(float(lo-ts.min()),0.);hot=max(float(ts.max()-hi),0.)
                    # Reheat-dominant recovery PI centre = lower comfort edge +0.5K.
                    # Cooling retains the V2 interval; this does not retune OCCUPIED.
                    band=(lo,min(hi,lo+1.)) if cold>hot else (lo,hi)
                    self.recovery=self.goal_core(band);self.ready_step=None;self.ready_count=0;self.recovery_history=[]
                if mode=='OCCUPIED':
                    # Update only when an actual occupied/comfort observation arrives.
                    if previous=='RECOVERY':
                        self.update_lead(obs)
                    self.core=self.parent(self.metadata,self.spec);self.resets+=1
                self.mode=mode
            self.counts[mode]+=1
            if ENABLE_FALLBACK:
                self.tracker.observe(h,d,float(obs[self.occupancy_idx]),float(obs[self.comfort_now_idx])>.5,False)
                if mode in ('OFF','WEEKEND') and self.tracker.fallback:
                    if self.fallback_core is None:self.fallback_core=self.parent(self.metadata,self.spec)
                    a=self.fallback_core.get_action(obs);self.offhour_steps+=1;self.changed_steps+=1;self.step+=1;return a
                if mode in ('RECOVERY','OCCUPIED'):self.fallback_core=None
            if mode=='OCCUPIED':a=self.core.get_action(obs)
            elif mode=='RECOVERY':
                # No post-hoc SAT/pressure overrides: RECOVERY goal core owns both.
                a=self.recovery.get_action(obs)
                gap=self.recovery_gap(obs);self.ready_count=self.ready_count+1 if gap<=0 else 0
                if self.ready_count>=3:
                    if self.ready_step is None:self.ready_step=self.step-2
                else:self.ready_step=None
                self.recovery_history.append((gap,bool(any(a['discrete_action'][c['run_discrete_idx']] for c in self.core.ahu_controllers))))
                self.offhour_steps+=1;self.changed_steps+=1
            else:
                a=self.blank();cont=a['continuous_action'];disc=a['discrete_action'];water=[]
                for ctrl in c.ahu_controllers:
                    key=ctrl['ahu_id'];ts=[c._denormalize_zone_temp(obs[i]) for _,i,_ in ctrl['zones']]
                    gap=max([lo-t for t in ts]+[t-hi for t in ts]+[0.]);margin=8 if mode=='WEEKEND' else 5
                    if not self.safety.get(key,False) and gap>=margin:
                        self.safety[key]=True;self.safety_ticks[key]=0;self.safety_starts+=1;self.safety_cores[key]=self.goal_core((lo-2,hi+2))
                    if not self.safety.get(key,False):continue
                    self.safety_ticks[key]+=1
                    if self.safety_ticks[key]>12 and gap<=2:
                        self.safety[key]=False;del self.safety_cores[key];continue
                    p=self.safety_cores[key];goal=self.heating_preference(p.get_action(obs),p,obs)
                    # Each safety core is discarded after its own handler episode.
                    indices=[ctrl['temp_idx'],ctrl.get('pressure_idx'),ctrl.get('recirc_idx')]
                    indices += [i for _,_,actions in ctrl['zones'] for i in actions.values()]
                    for i in indices:
                        if i is not None:cont[i]=goal['continuous_action'][i]
                    disc[ctrl['run_discrete_idx']]=1
                    if ctrl.get('pressure_idx') is not None:cont[ctrl['pressure_idx']]=np.float32(-1.)
                    water.append(goal['continuous_action'])
                valves=[idx for ctrl in c.ahu_controllers for _,_,acts in ctrl['zones'] for name,idx in acts.items() if name=='reheat_valve_percentage_command']
                heat=any(float(cont[i])>-.998 for i in valves)
                if heat and water:
                    for idx in (c.water_temp_idx,c.water_pressure_idx):
                        if idx is not None:cont[idx]=max(float(x[idx]) for x in water)
                    disc[c.water_discrete_idx]=1
                self.offhour_steps+=1;self.changed_steps+=1
            if ENABLE_FALLBACK and mode in ('OFF','WEEKEND') and self.tracker.window is not None and self.tracker.window not in self.tracker.seen:
                # observe() already counted this step; replace its safety flag with actual own action.
                self.tracker.safety+=int(any(a['discrete_action'][c['run_discrete_idx']] for c in self.core.ahu_controllers))
            self.step+=1;return a
    return Policy

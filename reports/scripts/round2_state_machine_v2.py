"""V2: isolated V12 goal cores for recovery/safety; no saturated manual recovery."""
import numpy as np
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
            self.counts={k:0 for k in ('OFF','WEEKEND','RECOVERY','OCCUPIED')};self.lead_updates=[]
        def goal_core(self,band):
            p=GoalCore(self.metadata,self.spec);p._comfort_band=tuple(band);p.comfort_temp_window=tuple(band);p.eco_temp_window=tuple(band);return p
        def blank(self):return {k:np.full(s.shape,-1 if k=='continuous_action' else 0,dtype=s.dtype) for k,s in self.spec.items()}
        def gap(self,obs):
            lo,hi=self.core._comfort_band;ts=[self.core._denormalize_zone_temp(obs[i]) for c in self.core.ahu_controllers for _,i,_ in c['zones']]
            return max([lo-t for t in ts]+[t-hi for t in ts]+[0.])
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
                if mode=='RECOVERY':self.recovery=self.goal_core((lo,hi));self.ready_step=None
                if mode=='OCCUPIED':
                    # Update only when an actual occupied/comfort observation arrives.
                    if previous=='RECOVERY':
                        old=self.lead_steps;miss=self.gap(obs)>.2
                        if miss:self.lead_steps=min(60,self.lead_steps+6)
                        elif self.ready_step is not None and self.step-self.ready_step>=12:self.lead_steps=max(12,self.lead_steps-3)
                        self.lead_updates.append(dict(step=self.step,old=old,new=self.lead_steps,missed=bool(miss)))
                    self.core=self.parent(self.metadata,self.spec);self.resets+=1
                self.mode=mode
            self.counts[mode]+=1
            if mode=='OCCUPIED':a=self.core.get_action(obs)
            elif mode=='RECOVERY':
                a=self.heating_preference(self.recovery.get_action(obs),self.recovery,obs)
                if self.gap(obs)<=0 and self.ready_step is None:self.ready_step=self.step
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
            self.step+=1;return a
    return Policy

"""Independent supervisor; V12 core is called ONLY in OCCUPIED mode.

This first experiment changes off-hours only. No comfort-edge tuning yet.
OFF requests minimum water setpoint: the simulator may still burn standby gas.
"""
import numpy as np
def make_policy(parent):
    class Policy:
        def __init__(self,metadata,spec,arm='combined'):
            if arm not in ('V12','combined','retain','fixed'):raise ValueError(arm)
            self.metadata=metadata;self.spec=spec;self.arm=arm;self.parent=parent
            self.core=parent(metadata,spec)
            for k in ('comfort_now_idx','occupancy_idx'):setattr(self,k,getattr(self.core,k))
            self.reset()
        def reset(self):
            self.core=self.parent(self.metadata,self.spec);self.mode=None;self.safety={};self.safety_ticks={}
            self.recovery_start=None;self.lead_steps=24;self.step=0
            self.changed_steps=self.offhour_steps=self.pump_off_steps=0
            self.counts={k:0 for k in ('OFF','WEEKEND','RECOVERY','OCCUPIED')};self.transitions=0;self.resets=0;self.safety_starts=0
        def _blank(self):
            return {k:np.full(s.shape,-1 if k=='continuous_action' else 0,dtype=s.dtype) for k,s in self.spec.items()}
        def get_action(self,obs):
            if self.arm=='V12':return self.core.get_action(obs)
            c=self.core;h,d=c._get_hour_and_day(obs);low,high=c._comfort_band
            occupied=float(obs[self.comfort_now_idx])>.5 or float(obs[self.occupancy_idx])>0
            lead=24 if self.arm=='fixed' else self.lead_steps
            mode='OCCUPIED' if occupied else ('RECOVERY' if c._steps_until_window(h,d)<=lead else ('WEEKEND' if d>=5 else 'OFF'))
            if mode!=self.mode:
                self.transitions+=1
                if mode=='RECOVERY':self.recovery_start=self.step
                if mode=='OCCUPIED' and self.arm!='retain':
                    self.core=self.parent(self.metadata,self.spec);c=self.core;self.resets+=1
                self.mode=mode
            self.counts[mode]+=1
            if mode=='OCCUPIED':action=c.get_action(obs)
            else:
                action=self._blank();cont=action['continuous_action'];disc=action['discrete_action'];anyheat=False;allready=True
                for ctrl in c.ahu_controllers:
                    zones=ctrl['zones'];temps=[c._denormalize_zone_temp(obs[i]) for v,i,a in zones]
                    cold=max([low-t for t in temps]+[0.]);hot=max([t-high for t in temps]+[0.]);allready &= cold<=0 and hot<=0
                    key=ctrl['ahu_id'];run=mode=='RECOVERY';margin=8 if mode=='WEEKEND' else 5
                    if mode!='RECOVERY':
                        if not self.safety.get(key,False) and max(cold,hot)>=margin:
                            self.safety[key]=True;self.safety_ticks[key]=0;self.safety_starts+=1
                        if self.safety.get(key,False):
                            self.safety_ticks[key]+=1
                            if self.safety_ticks[key]>=12 and max(cold,hot)<=2:self.safety[key]=False
                        run=self.safety.get(key,False)
                    if not run:continue
                    disc[ctrl['run_discrete_idx']]=1
                    heating=cold>hot;cont[ctrl['temp_idx']]=1 if heating else -1
                    if ctrl['pressure_idx'] is not None:cont[ctrl['pressure_idx']]=-1 if heating else 1
                    for (v,i,a),t in zip(zones,temps):
                        valve=a.get('reheat_valve_percentage_command');damper=a.get('supply_air_damper_percentage_command')
                        heat=t<low
                        if valve is not None:cont[valve]=1 if heat else -1
                        if damper is not None:cont[damper]=1 if heat or t>high else -1
                        anyheat |= heat
                if c.water_temp_idx is not None:cont[c.water_temp_idx]=1 if anyheat else -1
                if c.water_pressure_idx is not None:cont[c.water_pressure_idx]=1 if anyheat else -1
                disc[c.water_discrete_idx]=int(anyheat)
                if mode=='RECOVERY' and allready and self.recovery_start is not None:
                    # Update only from a completed recovery already observed, once/day.
                    elapsed=self.step-self.recovery_start+1
                    self.lead_steps=int(np.clip(np.ceil(.75*self.lead_steps+.25*(elapsed+6)),12,48));self.recovery_start=None
                self.offhour_steps+=1;self.changed_steps+=1
            self.step+=1;return action
    return Policy

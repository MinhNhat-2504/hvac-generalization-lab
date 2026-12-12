"""Public-only bounded gas intervention; coefficients locked after gas audit."""
import numpy as np

def make_policy(parent):
    class GasPolicy(parent):
        def __init__(self,metadata,spec,arm='combined'):
            if arm not in ('V12','combined'):raise ValueError(arm)
            self.energy_arm=arm
            super().__init__(metadata,spec)
            self._gas_clear()
        def _gas_clear(self):
            self.prestart_hours=1.
            self.changed_steps=self.offhour_steps=self.pump_off_steps=0
            self.gas_counts=dict(airflow=0,water=0,sat=0,early_start=0)
            self._gas_last={};self._gas_rates={};self._gas_step=0
        def reset(self):
            super().reset();self._gas_clear()
        def get_action(self,obs):
            if self.energy_arm=='V12':return super().get_action(obs)
            low,high=self._comfort_band
            # Learn warming rates only from observations already received.
            gaps=[];temps={}
            for c in self.ahu_controllers:
                for v,i,a in c['zones']:
                    t=float(self._denormalize_zone_temp(obs[i]));temps[v]=t
                    old=self._gas_last.get(v)
                    if old is not None and old[1] and .002<t-old[0]<.25:
                        rate=12*(t-old[0]);self._gas_rates[v]=.9*self._gas_rates.get(v,rate)+.1*rate
                    gaps.append(max(low+.3-t,0)/max(.25,self._gas_rates.get(v,.5)))
            lead=float(np.clip(max(gaps,default=1.)+.25,1.,3.))
            self.prestart_hours=lead
            action=super().get_action(obs)
            before={k:v.copy() for k,v in action.items()};cont=action['continuous_action'];disc=action['discrete_action']
            hour,day=self._get_hour_and_day(obs);until=self._steps_until_window(hour,day)
            recovery=0<until<=lead*12
            if recovery and lead>1.:self.gas_counts['early_start']+=1
            alltemps=list(temps.values());valves=[]
            for h,c in enumerate(self.ahu_controllers):
                zone=[temps[v] for v,i,a in c['zones']]
                heat=[]
                for v,i,a in c['zones']:
                    idx=a.get('reheat_valve_percentage_command');opening=(float(cont[idx])+1)/2 if idx is not None else 0.
                    valves.append(opening);heat.append(opening)
                    damper=a.get('supply_air_damper_percentage_command')
                    if not recovery and disc[c['run_discrete_idx']] and opening>.05 and low+.3<=temps[v]<=high-.5 and damper is not None:
                        native=(float(cont[damper])+1)/2
                        cont[damper]=np.float32(2*max(.1,.85*native)-1);self.gas_counts['airflow']+=1
                    self._gas_last[v]=(temps[v],bool(disc[c['run_discrete_idx']] and opening>.05))
                binding=self._lift_bindings[h]
                if not recovery and zone and binding is not None and disc[c['run_discrete_idx']] and sum(x>.05 for x in heat)>=max(1,len(heat)/2) and max(zone)<high-.5:
                    norm=binding[0];idx=c['temp_idx'];old=self.native(norm,float(cont[idx]));new=min(norm['max_native_value'],old+1.)
                    cont[idx]=np.float32(norm['min_normalized_value']+(new-norm['min_native_value'])/(norm['max_native_value']-norm['min_native_value'])*(norm['max_normalized_value']-norm['min_normalized_value']))
                    self.gas_counts['sat']+=int(new>old)
            # A small setpoint reset, never a pump-off surrogate. Veto cold/recovery.
            if not recovery and alltemps and min(alltemps)>=low+.3 and max(valves,default=1.)<.7 and self.water_temp_idx is not None:
                idx=self.water_temp_idx;old=float(cont[idx]);cont[idx]=np.float32(max(-1.,old-.2));self.gas_counts['water']+=int(float(cont[idx])<old)
            self.changed_steps+=int(any(not np.array_equal(before[k],action[k]) for k in action))
            self._gas_step+=1
            return action
    return GasPolicy

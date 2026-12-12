"""Small public-only energy experiment around frozen V12; not yet V13."""
import numpy as np

def make_policy(parent):
    class EnergyPolicy(parent):
        def __init__(self,metadata,spec,arm='combined'):
            if arm not in ('V12','setback','pump','combined'):raise ValueError(arm)
            self.energy_arm=arm
            self.changed_steps=self.offhour_steps=self.pump_off_steps=0
            super().__init__(metadata,spec)
            if not hasattr(self,'occupancy_idx'):raise ValueError('Frozen public occupancy mapping required')
            self._energy_occupants=self.occupancy_idx
        def reset(self):
            super().reset();self.changed_steps=self.offhour_steps=self.pump_off_steps=0
        def get_action(self,obs):
            action=super().get_action(obs)
            if self.energy_arm=='V12':return action
            # Preserve V12 state evolution and actual occupied/prestart commands.
            hour,day=self._get_hour_and_day(obs)
            people=float(obs[self._energy_occupants])
            eligible=people<=0 and float(obs[self.comfort_now_idx])<=.5 and self._steps_until_window(hour,day)>24
            if not eligible:return action
            before={k:v.copy() for k,v in action.items()};cont=action['continuous_action'];disc=action['discrete_action']
            if self.energy_arm in ('setback','combined'):
                low,high=self._comfort_band
                for ctrl in self.ahu_controllers:
                    temps=[self._denormalize_zone_temp(obs[i]) for i in ctrl['zone_obs_indices']]
                    # Dynamic outside-window rest, with bounded2K excursion.
                    if temps and all(np.isfinite(t) and low-2<=t<=high+2 for t in temps):
                        disc[ctrl['run_discrete_idx']]=0
                        for v,i,a in ctrl['zones']:
                            valve=a.get('reheat_valve_percentage_command')
                            if valve is not None:cont[valve]=np.float32(-1.)
                        self.offhour_steps+=1
            if self.energy_arm in ('pump','combined'):
                valves=[a['reheat_valve_percentage_command'] for ctrl in self.ahu_controllers for v,i,a in ctrl['zones'] if 'reheat_valve_percentage_command' in a]
                if valves and all((float(cont[i])+1)/2<=.001 for i in valves):
                    disc[self.water_discrete_idx]=0
                    if self.water_pressure_idx is not None:cont[self.water_pressure_idx]=np.float32(-1.)
                    if self.water_temp_idx is not None:cont[self.water_temp_idx]=np.float32(-1.)
                    self.pump_off_steps+=1
            self.changed_steps+=int(any(not np.array_equal(before[k],action[k]) for k in action))
            return action
    return EnergyPolicy

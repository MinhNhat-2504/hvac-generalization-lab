"""Causal warm-weather rest; development hypothesis, not climate-ID dispatch."""
from collections import deque
import numpy as np
def make_policy(parent):
    class Policy(parent):
        def __init__(self,metadata,spec,arm='combined'):
            if arm not in ('V12','combined'):raise ValueError(arm)
            self.climate_arm=arm;super().__init__(metadata,spec);self._clear_climate()
        def _clear_climate(self):
            self.history=deque(maxlen=288);self.changed_steps=self.offhour_steps=self.pump_off_steps=0
        def reset(self):super().reset();self._clear_climate()
        def get_action(self,obs):
            action=super().get_action(obs)
            if self.climate_arm=='V12':return action
            readings=[float(obs[c['oat_idx']]) for c in self.ahu_controllers if c.get('oat_idx') is not None]
            if not readings or not all(np.isfinite(x) and 200<x<350 for x in readings):self.history.clear();return action
            outside=float(np.mean(readings));self.history.append(outside)
            h,d=self._get_hour_and_day(obs)
            eligible=(len(self.history)>=24 and np.mean(self.history)>=291.15 and outside>=288.15
              and float(obs[self.occupancy_idx])<=0 and float(obs[self.comfort_now_idx])<=.5
              and self._steps_until_window(h,d)>36)
            if not eligible:return action
            before={k:v.copy() for k,v in action.items()};cont=action['continuous_action'];disc=action['discrete_action'];low,high=self._comfort_band
            for c in self.ahu_controllers:
                temps=[self._denormalize_zone_temp(obs[i]) for i in c['zone_obs_indices']]
                if temps and all(np.isfinite(t) and low+.5<=t<=high+2 for t in temps):
                    disc[c['run_discrete_idx']]=0
                    for v,i,a in c['zones']:
                        idx=a.get('reheat_valve_percentage_command')
                        if idx is not None:cont[idx]=np.float32(-1.)
                    self.offhour_steps+=1
            self.changed_steps+=int(any(not np.array_equal(before[k],action[k]) for k in action))
            return action
    return Policy

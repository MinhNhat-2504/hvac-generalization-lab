"""Bounded public-observation feedback for an actively held cooling command.

Append after a frozen V12 standalone policy (or pass that class to factory).
This does not claim a comfort guarantee; such guards require rollout evidence.
"""
import numpy as np


def room_feedback(temperatures, low, high, supply, flows, sat_enabled, flow_enabled):
    temperatures=np.asarray(temperatures,dtype=float)
    flows=np.asarray(flows,dtype=float)
    if temperatures.shape!=flows.shape or not np.isfinite(temperatures).all():
        raise ValueError('Invalid room observations')
    hot=np.clip((temperatures-(high-.25))/.5,0,1)
    cold=np.clip(((low+.25)-temperatures)/.5,0,1)
    sat=float(supply)
    if sat_enabled:
        if np.any(cold>0):sat+=.5*float(cold.max())
        elif temperatures.min()>low+.5:sat-=.5*float(hot.max())
    desired=flows*(1+.15*hot-.15*cold) if flow_enabled else flows.copy()
    return sat,desired


def make_feedback_class(parent):
    class HeldFeedbackPolicy(parent):
        def configure_feedback(self,mode):
            if mode not in ('disabled','sat','flow','both'):raise ValueError('Unknown feedback mode')
            self.feedback_mode=mode;self.feedback_changes=0;self.feedback_vetoes=0

        def get_action(self,obs):
            before=list(self._hold_left)
            action=super().get_action(obs)
            if self.feedback_mode=='disabled':return action
            cont,disc=action['continuous_action'],action['discrete_action']
            for h,c in enumerate(self.ahu_controllers):
                # Only repeated hold commands, never an AHU newly started or
                # refreshed by the underlying controller this step.
                if not (before[h]>0 and self._hold_left[h]==before[h]-1 and disc[c['run_discrete_idx']]):continue
                binding=self._lift_bindings[h];pnorm=self._pressure_norms[h]
                if binding is None or pnorm is None or c.get('pressure_idx') is None:continue
                norm,meters,qindices=binding
                zones=c['zones']
                ti=[a['supply_air_damper_percentage_command'] for _,_,a in zones]
                vi=[a['reheat_valve_percentage_command'] for _,_,a in zones]
                # Preserve reheat and avoid manipulating a mixed heating step.
                if any(cont[i]>-1+1e-7 for i in vi):continue
                temps=np.array([self._denormalize_zone_temp(obs[i]) for _,i,_ in zones],dtype=float)
                maxflows=np.array([obs[i] for i in qindices],dtype=float)
                if not np.isfinite(temps).all() or not np.isfinite(maxflows).all() or np.any(maxflows<=0):continue
                supply=self.native(norm,float(cont[c['temp_idx']]))
                if supply>=temps.min()-.25:continue
                pressure=self.native_pressure(h,float(cont[c['pressure_idx']]))
                flows=np.maximum(self.damper_floor,(cont[ti].astype(float)+1)/2)*maxflows*np.sqrt(pressure/self.flow_design_pressure_pa)
                sat,desired=room_feedback(temps,*self._comfort_band,supply,flows,
                                         self.feedback_mode in ('sat','both'),self.feedback_mode in ('flow','both'))
                new=cont.copy()
                normalized=norm['min_normalized_value']+(sat-norm['min_native_value'])/(norm['max_native_value']-norm['min_native_value'])*(norm['max_normalized_value']-norm['min_normalized_value'])
                new[c['temp_idx']]=np.float32(np.clip(normalized,norm['min_normalized_value'],norm['max_normalized_value']))
                if self.feedback_mode in ('flow','both'):
                    observed,speed=(float(obs[i]) for i in meters)
                    if not np.isfinite(observed+speed) or observed<=.01 or not .001<speed<=1.0001:
                        self.feedback_vetoes+=1;continue
                    if desired.sum()>.95*observed/speed:
                        self.feedback_vetoes+=1;continue
                    required=max(self.pressure_floor_pa,float(np.max((desired/maxflows/self.target_opening)**2*self.flow_design_pressure_pa)))
                    raw=self.last_parent_action
                    cap=self.native_pressure(h,float(raw['continuous_action'][c['pressure_idx']]))
                    if required>max(cap,pressure)+1e-6:
                        self.feedback_vetoes+=1;continue
                    value=pnorm['min_normalized_value']+(required-pnorm['min_native_value'])/(pnorm['max_native_value']-pnorm['min_native_value'])*(pnorm['max_normalized_value']-pnorm['min_normalized_value'])
                    new[c['pressure_idx']]=np.float32(value)
                    realized_p=self.native_pressure(h,float(new[c['pressure_idx']]))
                    opening=desired/(maxflows*np.sqrt(realized_p/self.flow_design_pressure_pa))
                    if not np.isfinite(opening).all() or np.any(opening<self.damper_floor) or np.any(opening>1):
                        self.feedback_vetoes+=1;continue
                    new[ti]=np.asarray(2*opening-1,dtype=np.float32)
                    realized=np.maximum(self.damper_floor,(new[ti].astype(float)+1)/2)*maxflows*np.sqrt(realized_p/self.flow_design_pressure_pa)
                    if np.max(np.abs(realized/desired-1))>1e-6:
                        self.feedback_vetoes+=1;continue
                if not np.array_equal(new,cont):
                    cont[:]=new;self.feedback_changes+=1
            return action
    return HeldFeedbackPolicy

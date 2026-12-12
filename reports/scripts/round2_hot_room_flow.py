"""One-sided held-flow correction: no SAT change or cold-room flow reduction."""
import numpy as np


def hot_multipliers(current,previous,high):
    current=np.asarray(current,dtype=float);previous=np.asarray(previous,dtype=float)
    if current.shape!=previous.shape or not np.isfinite(current).all() or not np.isfinite(previous).all():raise ValueError('Invalid temperatures')
    # Do not add flow to a room already cooling rapidly on the last received
    # readings. This is a heuristic using aged sensors, not a guarantee.
    return 1+.15*np.clip((current-high)/.5,0,1)*(current-previous>=-.05)


def make_feedback_class(parent):
    class HotRoomFlowPolicy(parent):
        def configure_feedback(self,mode):
            if mode not in ('disabled','occupied_hot','prestart_hot'):raise ValueError('Unknown mode')
            self.feedback_mode=mode;self.feedback_changes=0;self.feedback_vetoes=0;self.hot_previous={}

        def get_action(self,obs):
            before=list(self._hold_left);action=super().get_action(obs)
            if self.feedback_mode=='disabled':return action
            current={v:float(self._denormalize_zone_temp(obs[i])) for c in self.ahu_controllers for v,i,_ in c['zones']}
            previous=self.hot_previous;self.hot_previous=current
            occupied=float(obs[self.occupancy_idx])>0
            if not (occupied or (self.feedback_mode=='prestart_hot' and self._in_pi_window(obs))):return action
            cont,disc=action['continuous_action'],action['discrete_action']
            for h,c in enumerate(self.ahu_controllers):
                if not (before[h]>0 and self._hold_left[h]==before[h]-1 and disc[c['run_discrete_idx']]):continue
                binding=self._lift_bindings[h];pnorm=self._pressure_norms[h]
                if binding is None or pnorm is None or c.get('pressure_idx') is None:continue
                norm,meters,qindices=binding;zones=c['zones']
                if any(v not in previous for v,_,_ in zones):continue
                ti=[a['supply_air_damper_percentage_command'] for _,_,a in zones]
                vi=[a['reheat_valve_percentage_command'] for _,_,a in zones]
                if any(cont[i]>-1+1e-7 for i in vi):continue
                temps=np.array([current[v] for v,_,_ in zones])
                prev=np.array([previous[v] for v,_,_ in zones])
                multiplier=hot_multipliers(temps,prev,self._comfort_band[1])
                if not np.any(multiplier>1):continue
                maximum=np.array([obs[i] for i in qindices],dtype=float)
                if not np.isfinite(maximum).all() or np.any(maximum<=0):continue
                supply=self.native(norm,float(cont[c['temp_idx']]))
                if supply>=temps.min()-.25:continue
                pressure=self.native_pressure(h,float(cont[c['pressure_idx']]))
                original=np.maximum(self.damper_floor,(cont[ti].astype(float)+1)/2)*maximum*np.sqrt(pressure/self.flow_design_pressure_pa)
                desired=original*multiplier
                observed,speed=(float(obs[i]) for i in meters)
                if not np.isfinite(observed+speed) or observed<=.01 or not .001<speed<=1.0001 or desired.sum()>.95*observed/speed:
                    self.feedback_vetoes+=1;continue
                required=max(self.pressure_floor_pa,float(np.max((desired/maximum/self.target_opening)**2*self.flow_design_pressure_pa)))
                cap=self.native_pressure(h,float(self.last_parent_action['continuous_action'][c['pressure_idx']]))
                if required>max(cap,pressure)+1e-6:self.feedback_vetoes+=1;continue
                normalized=pnorm['min_normalized_value']+(required-pnorm['min_native_value'])/(pnorm['max_native_value']-pnorm['min_native_value'])*(pnorm['max_normalized_value']-pnorm['min_normalized_value'])
                new=cont.copy();new[c['pressure_idx']]=np.float32(normalized)
                realized_pressure=self.native_pressure(h,float(new[c['pressure_idx']]))
                opening=desired/(maximum*np.sqrt(realized_pressure/self.flow_design_pressure_pa))
                if not np.isfinite(opening).all() or np.any(opening<self.damper_floor) or np.any(opening>1):self.feedback_vetoes+=1;continue
                new[ti]=np.asarray(2*opening-1,dtype=np.float32)
                realized=np.maximum(self.damper_floor,(new[ti].astype(float)+1)/2)*maximum*np.sqrt(realized_pressure/self.flow_design_pressure_pa)
                if np.max(np.abs(realized/desired-1))>1e-6:self.feedback_vetoes+=1;continue
                # Neither SAT, reheat, nor run/hold state is edited here.
                if not np.array_equal(new,cont):cont[:]=new;self.feedback_changes+=1
            return action
    return HotRoomFlowPolicy

"""Bounded joint SAT/flow proxy guard using received public observations only.

q*(T-SAT) is a cooling proxy, not a measured heat rate or comfort guarantee.
Mechanical-cooling eligibility avoids assuming the SAT setpoint equals mixed
air supply when outside air or a room is colder than that setpoint.
"""
import numpy as np


def cooling_targets(temperature,previous,base_flow,supply,low,high,remembered=None):
    t=np.asarray(temperature,dtype=float);prev=np.asarray(previous,dtype=float);q=np.asarray(base_flow,dtype=float)
    if t.shape!=prev.shape or t.shape!=q.shape or not np.isfinite(np.r_[t,prev,q,supply,low,high]).all() or np.any(q<0):raise ValueError('Invalid public inputs')
    planning=t+np.clip(2*(t-prev),-.5,.5)
    base=q*np.maximum(planning-supply,0.)
    hot=(planning>high-.25)&(t-prev>=-.05)
    target=base.copy();target[hot]*=1+.1*np.clip((planning[hot]-(high-.25))/.5,0,1)
    if remembered is not None:
        remembered=np.asarray(remembered,dtype=float)
        if remembered.shape!=t.shape or not np.isfinite(remembered).all() or np.any(remembered<0):raise ValueError('Invalid remembered proxy')
        target[hot]=np.maximum(target[hot],.95*remembered[hot])
    return planning,base,target,hot


def make_feedback_class(parent):
    class JointCoolingPolicy(parent):
        def configure_feedback(self,mode):
            if mode not in ('disabled','joint_now','joint_memory'):raise ValueError('Unknown mode')
            self.feedback_mode=mode;self.feedback_changes=0;self.feedback_vetoes=0
            self.joint_previous={};self.joint_memory={};self.joint_reports=[]

        def reset(self):
            mode=getattr(self,'feedback_mode',None);super().reset()
            if mode is not None:self.configure_feedback(mode)

        def get_action(self,obs):
            action=super().get_action(obs)
            if self.feedback_mode=='disabled':return action
            current={v:float(self._denormalize_zone_temp(obs[i])) for c in self.ahu_controllers for v,i,_ in c['zones']}
            previous=self.joint_previous;self.joint_previous=current
            if not (float(obs[self.occupancy_idx])>0 or self._in_pi_window(obs)):
                self.joint_memory={};return action
            cont,disc=action['continuous_action'],action['discrete_action'];new_memory={}
            for h,c in enumerate(self.ahu_controllers):
                binding=self._lift_bindings[h];pn=self._pressure_norms[h]
                if binding is None or pn is None or c.get('pressure_idx') is None or c.get('oat_idx') is None or not disc[c['run_discrete_idx']]:continue
                norm,meters,qindices=binding;zones=c['zones']
                ti=[a['supply_air_damper_percentage_command'] for _,_,a in zones]
                vi=[a['reheat_valve_percentage_command'] for _,_,a in zones]
                if any(cont[i]>-1+1e-7 for i in vi):continue
                t=np.array([current[v] for v,_,_ in zones]);prev=np.array([previous.get(v,current[v]) for v,_,_ in zones])
                maximum=np.array([obs[i] for i in qindices],dtype=float);outside=float(obs[c['oat_idx']])
                if not np.isfinite(np.r_[t,prev,maximum,outside]).all() or np.any(maximum<=0):continue
                supply=self.native(norm,float(cont[c['temp_idx']]))
                pressure=self.native_pressure(h,float(cont[c['pressure_idx']]))
                base_flow=np.maximum(self.damper_floor,(cont[ti].astype(float)+1)/2)*maximum*np.sqrt(pressure/self.flow_design_pressure_pa)
                remembered=np.array([self.joint_memory.get(v,0.) for v,_,_ in zones]) if self.feedback_mode=='joint_memory' else None
                planning,base_proxy,target,hot=cooling_targets(t,prev,base_flow,supply,*self._comfort_band,remembered)
                new_memory.update({v:float(value) for (v,_,_),value in zip(zones,base_proxy)})
                if not np.any(hot) or np.min(np.r_[t,planning,outside])<supply+.25:continue
                observed,speed=(float(obs[i]) for i in meters)
                if not np.isfinite(observed+speed) or observed<=.01 or not .001<speed<=1.0001:continue
                capacity=.95*observed/speed
                cap=max(pressure,self.native_pressure(h,float(self.last_parent_action['continuous_action'][c['pressure_idx']])))
                choices=[]
                # Fixed feasibility search, not a tuned model or rollout planner.
                for reduction in (0.,.25,.5,.75,1.):
                    desired_supply=max(norm['min_native_value'],supply-reduction)
                    sn=norm['min_normalized_value']+(desired_supply-norm['min_native_value'])/(norm['max_native_value']-norm['min_native_value'])*(norm['max_normalized_value']-norm['min_normalized_value'])
                    new=cont.copy();new[c['temp_idx']]=np.float32(sn)
                    actual_supply=self.native(norm,float(new[c['temp_idx']]))
                    gap=planning-actual_supply
                    if np.any(gap<=.25):continue
                    desired=target/gap
                    if desired.sum()>capacity or np.any(desired>1.15*base_flow+1e-10):continue
                    required=max(self.pressure_floor_pa,float(np.max((desired/maximum/self.target_opening)**2*self.flow_design_pressure_pa)))
                    if required>cap+1e-6:continue
                    pressure_n=pn['min_normalized_value']+(required-pn['min_native_value'])/(pn['max_native_value']-pn['min_native_value'])*(pn['max_normalized_value']-pn['min_normalized_value'])
                    new[c['pressure_idx']]=np.float32(pressure_n)
                    actual_pressure=self.native_pressure(h,float(new[c['pressure_idx']]))
                    opening=desired/(maximum*np.sqrt(actual_pressure/self.flow_design_pressure_pa))
                    if not np.isfinite(opening).all() or np.any(opening<self.damper_floor) or np.any(opening>1):continue
                    new[ti]=np.asarray(2*opening-1,dtype=np.float32)
                    delivered=np.maximum(self.damper_floor,(new[ti].astype(float)+1)/2)*maximum*np.sqrt(actual_pressure/self.flow_design_pressure_pa)
                    proxy=delivered*(planning-actual_supply)
                    if np.max(np.abs(proxy/target-1))>1e-6:continue
                    if np.any(proxy[~hot]>base_proxy[~hot]*(1+1e-6)+1e-10):continue
                    choices.append((actual_pressure*delivered.sum(),new,proxy,delivered,actual_supply))
                if not choices:self.feedback_vetoes+=1;continue
                _,selected,proxy,delivered,actual_supply=min(choices,key=lambda x:x[0])
                if np.array_equal(selected,cont):continue
                cont[:]=selected;self.feedback_changes+=1
                new_memory.update({v:float(value) for (v,_,_),value in zip(zones,proxy)})
                self.joint_reports.append(dict(ahu=c['ahu_id'],planning_K=planning.tolist(),hot=hot.tolist(),base_proxy=base_proxy.tolist(),
                    target_proxy=target.tolist(),selected_proxy=proxy.tolist(),base_flow=base_flow.tolist(),selected_flow=delivered.tolist(),
                    base_sat_K=supply,selected_sat_K=actual_supply,fan_proxy_objective='pressure*total_flow'))
            self.joint_memory=new_memory
            return action
    return JointCoolingPolicy

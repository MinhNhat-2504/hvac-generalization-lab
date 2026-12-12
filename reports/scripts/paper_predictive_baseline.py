"""Public-observation online shooting supervisor; not full-plant MPC.

The inherited V10 chooses switching/heating. This layer chooses a bounded
cooling action with a learned model and a constant-action finite horizon.
One-step sensor age is explicit: the next received increment is attributed
to the preceding command, never to the command just being selected.
"""
import time
import numpy as np


class OnlineDynamics:
    def __init__(self, zones, ridge=10.):
        self.weights=np.zeros((zones,6))
        self.cov=np.broadcast_to(np.eye(6)/ridge,(zones,6,6)).copy()
        self.count=0;self.absolute_error=0.;self.scored=0

    def update(self, x, delta):
        if x.shape!=self.weights.shape or delta.shape!=(len(x),):
            raise ValueError('model dimensions differ')
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(delta)):
            raise ValueError('nonfinite online sample')
        predicted=np.einsum('ij,ij->i',x,self.weights)
        if self.count>=48:
            self.absolute_error+=float(np.abs(delta-predicted).sum());self.scored+=len(x)
        px=np.einsum('ijk,ik->ij',self.cov,x)
        gain=px/(1.+np.einsum('ij,ij->i',x,px))[:,None]
        self.weights+=gain*(delta-predicted)[:,None]
        self.cov-=np.einsum('ij,ik->ijk',gain,px)
        self.cov=(self.cov+self.cov.transpose(0,2,1))/2
        self.count+=1

    def predict(self,x):
        return np.clip(np.einsum('ij,ij->i',x,self.weights),-.5,.5)


def native(value, norm):
    return norm['min_native_value']+(value-norm['min_normalized_value'])*(norm['max_native_value']-norm['min_native_value'])/(norm['max_normalized_value']-norm['min_normalized_value'])


class PredictiveSupervisor:
    def __init__(self, base, horizon=6, effort_weight=.01, enabled=True):
        if horizon not in (6,12) or effort_weight not in (.001,.01,.1):
            raise ValueError('outside fixed development grid')
        self.base=base;self.horizon=horizon;self.effort_weight=effort_weight;self.enabled=enabled
        self.zones=[(v,i,a,c) for c in base.ahu_controllers for v,i,a in c['zones']]
        self.norms=base.metadata['action_normalization_metadata']
        self.reset_model()

    def reset_model(self):
        self.model=OnlineDynamics(len(self.zones));self.previous_temperature=None
        self.previous_action=None;self.pending_features=None
        self.calls=0;self.changed=0;self.searches=0;self.seconds=0.;self.candidate_evaluations=0

    def reset(self):
        self.base.reset();self.reset_model()

    def _temperatures(self,obs):
        return np.array([self.base._denormalize_zone_temp(obs[i]) for _,i,_,_ in self.zones])

    def features(self,temp,trend,obs,action):
        rows=[];cont=action['continuous_action'];disc=action['discrete_action']
        for z,(_,_,indices,c) in enumerate(self.zones):
            satnorm=self.norms.get(c['ahu_id']+'_supply_air_temperature_setpoint',self.norms.get('supply_air_temperature_setpoint'))
            pn=self.norms.get(c['ahu_id']+'_supply_air_static_pressure_setpoint',self.norms.get('supply_air_static_pressure_setpoint'))
            if satnorm is None or pn is None:raise ValueError('missing public normalization')
            sat=native(float(cont[c['temp_idx']]),satnorm)
            pressure=max(0.,native(float(cont[c['pressure_idx']]),pn))
            flow=int(disc[c['run_discrete_idx']])*max(.1,(float(cont[indices['supply_air_damper_percentage_command']])+1)/2)*np.sqrt(pressure/2000.)
            valve=(float(cont[indices['reheat_valve_percentage_command']])+1)/2
            outside=float(obs[c['oat_idx']])
            if not 150<outside<350:raise ValueError('outdoor sensor is not native Kelvin')
            rows.append([1.,(outside-temp[z])/20.,np.clip(trend[z],-1,1),flow*(min(sat,temp[z])-temp[z])/10.,flow*valve*int(disc[self.base.water_discrete_idx]),(temp[z]-sum(self.base._comfort_band)/2)/5.])
        return np.asarray(rows)

    def candidates(self,action):
        yield action
        # Joint handler direction avoids exponential enumeration with layout size.
        for sat_shift,pressure_shift in ((-.1,0.),(.1,0.),(0.,-.15),(0.,.15)):
            trial={k:np.array(v,copy=True) for k,v in action.items()}
            for c in self.base.ahu_controllers:
                if not action['discrete_action'][c['run_discrete_idx']]:continue
                if any(self.base._zone_u.get(v,0.)<0 for v,_,_ in c['zones']):continue
                for index,shift in ((c['temp_idx'],sat_shift),(c['pressure_idx'],pressure_shift)):
                    trial['continuous_action'][index]=np.clip(float(action['continuous_action'][index])+shift,-1.,1.)
            yield trial

    def score(self,temp,trend,obs,action):
        predicted=temp.copy();low,high=self.base._comfort_band
        score=0.;step_trend=trend.copy()
        # Future disturbances/occupancy are held at their last public value.
        for h in range(self.horizon):
            command=self.previous_action if h==0 else action
            delta=self.model.predict(self.features(predicted,step_trend,obs,command))
            predicted+=delta;step_trend=delta
            score+=float(np.mean(np.maximum(low-predicted,0.)**2+np.maximum(predicted-high,0.)**2))
        effort=0.
        for c in self.base.ahu_controllers:
            if action['discrete_action'][c['run_discrete_idx']]:
                pressure=(float(action['continuous_action'][c['pressure_idx']])+1)/2
                cold=(1-float(action['continuous_action'][c['temp_idx']]))/2
                effort+=pressure**1.5+.25*cold
        return score/self.horizon+self.effort_weight*effort/max(1,len(self.base.ahu_controllers))

    def get_action(self,obs):
        started=time.perf_counter();temp=self._temperatures(obs)
        if not np.all(np.isfinite(temp)):raise ValueError('nonfinite room observation')
        trend=np.zeros_like(temp) if self.previous_temperature is None else temp-self.previous_temperature
        if self.pending_features is not None:self.model.update(self.pending_features,trend)
        inherited=self.base.get_action(obs);chosen=inherited
        if self.enabled and self.calls>=288 and self.model.count>=48:
            options=list(self.candidates(inherited));scores=[self.score(temp,trend,obs,a) for a in options]
            chosen=options[int(np.argmin(scores))];self.searches+=1;self.candidate_evaluations+=len(options)
            self.changed+=int(any(not np.array_equal(chosen[k],inherited[k]) for k in chosen))
        # o[t+1]-o[t] reflects a[t-1] under the shipped one-step aged sensor.
        self.pending_features=None if self.previous_action is None else self.features(temp,trend,obs,self.previous_action)
        self.previous_action={k:np.array(v,copy=True) for k,v in chosen.items()}
        self.previous_temperature=temp.copy();self.calls+=1;self.seconds+=time.perf_counter()-started
        return chosen

    def report(self):
        return dict(calls=self.calls,searches=self.searches,changed_steps=self.changed,
                    candidate_evaluations=self.candidate_evaluations,controller_seconds=self.seconds,
                    online_samples=self.model.count,prequential_mae=None if not self.model.scored else self.model.absolute_error/self.model.scored,
                    scope='V10-backed limited-action online predictive supervisor; not full G36/MPC/RL or calibrated cooling-cost model')

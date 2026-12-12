"""Public-only prequential effective-scale/saturation hypotheses; shadow only.

No separately identified Kv/capacitance, private plant state or reward input.
Fixed shape bank, no post-outcome grid tuning. Scores are predictive, not
causal identification of an actuator's physical saturation threshold.
"""
import numpy as np

SHAPES=tuple((a,cap) for a in (.003,.01,.03,.1,.3,1.,3.) for cap in (303.15,308.15,313.15))


def public_inputs(extract,context,t,action):
    """Return [air dose, outside gap, public occupants] and coil hypotheses.

    Effective alpha absorbs unknown water/air capacity ratio and hydraulic
    scale. Loop-header coupling is not identified by this approximation.
    Water sensor required: do not silently replace it with its setpoint.
    """
    base=extract.base;cont=action['continuous_action'];disc=action['discrete_action']
    if context['water'] is None or base.water_pressure_idx is None:
        raise ValueError('Public water sensor and pressure command required')
    norm=extract.norms['differential_pressure_setpoint']
    pressure=base.native(norm,float(cont[base.water_pressure_idx]))
    if not np.isfinite(pressure) or pressure<0:raise ValueError('Invalid water pressure')
    n=len(t);u=np.zeros((n,3));heat=np.zeros((n,22));raw=np.zeros((n,5))
    for handler in context['handlers']:
        c=handler['ctrl'];idx=handler['positions'];fan=float(disc[c['run_discrete_idx']])
        sat=base.native(handler['satnorm'],float(cont[c['temp_idx']]))
        ap=base.native_pressure(handler['h'],float(cont[c['pressure_idx']]))
        damper=np.array([max(base.damper_floor,(float(cont[a['supply_air_damper_percentage_command']])+1)/2) for _,_,a in c['zones']])
        q=fan*damper*handler['maximum']*np.sqrt(ap/base.flow_design_pressure_pa)
        if q.sum()>0:q*=min(1.,handler['capacity']/q.sum())
        recirc=base.native(handler['recircnorm'],float(cont[c['recirc_idx']]))
        returned=float(q@t[idx]/q.sum()) if q.sum()>0 else float(np.mean(t[idx]))
        supply=min(sat,recirc*returned+(1-recirc)*handler['outside'])
        gap=max(context['water']-supply,0.)
        for j,z in enumerate(idx):
            a=c['zones'][j][2];v=np.clip((float(cont[a['reheat_valve_percentage_command']])+1)/2,0,1)
            hydraulic=v*np.sqrt(pressure)
            u[z]=[q[j]*(supply-t[z])/10,(handler['outside']-t[z])/20,context['occupants']/max(1,n)/10]
            # All hypotheses vanish with zero delivered airflow. In the
            # water-limited regime q cancels, rather than multiplying twice.
            heat[z,0]=hydraulic*gap/50 if q[j]>0 else 0.
            for k,(alpha,cap) in enumerate(SHAPES,1):
                heat[z,k]=min(alpha*hydraulic*gap,q[j]*gap,q[j]*max(cap-supply,0.))/10
            raw[z]=[q[j],v,supply,context['water'],pressure]
    if not np.isfinite(u).all() or not np.isfinite(heat).all():raise ValueError('Nonfinite public inputs')
    return u,heat,raw


class OnlineReheat:
    def __init__(self,zones):self.zones=int(zones);self.reset()

    def reset(self):
        n=self.zones;e=22
        self.gain=np.zeros((n,e,4));self.cov=np.tile(np.eye(4)/.1,(n,e,1,1))
        self.loss=np.zeros((n,e));self.count=np.zeros(n,dtype=int);self.excited=np.zeros(n,dtype=int)
        self.pending=None;self.last=None;self.delta=None;self.labels=0

    def queue(self,t,u,heat,stratum,index):
        if self.pending is not None:raise ValueError('Await next observation before overwriting frame')
        if np.shape(t)!=(self.zones,) or np.shape(u)!=(self.zones,3) or np.shape(heat)!=(self.zones,22):raise ValueError('Shape mismatch')
        if not all(np.isfinite(v).all() for v in (t,u,heat,stratum)):raise ValueError('Nonfinite frame')
        if self.last is not None and index<=self.last['index']:raise ValueError('Noncausal frame')
        self.pending=dict(t=np.array(t,copy=True),u=self.doses(u,heat),stratum=np.array(stratum,copy=True),index=int(index))

    @staticmethod
    def doses(u,heat):
        return np.concatenate([np.broadcast_to(u[:,None,:],(len(u),22,3)),heat[:,:,None]],axis=2)

    def observe(self,t,index):
        t=np.asarray(t,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid received temperature')
        if self.pending is None:return
        f=self.pending
        if index!=f['index']+1:raise ValueError('Only next received observation is a training label')
        delta=t-f['t']
        if self.last is not None:
            du=f['u']-self.last['u'];dy=delta-self.delta
            eligible=np.all(f['stratum']==self.last['stratum'],axis=1)
            # Score BEFORE fitting this label. Stable public mode/fan/headcount
            # reduces some confounding, but cannot identify hidden background.
            pred=np.einsum('nej,nej->ne',self.gain,du)
            self.loss[eligible]=.99*self.loss[eligible]+.01*(dy[eligible,None]-pred[eligible])**2
            for z in np.flatnonzero(eligible):
                px=np.einsum('eij,ej->ei',self.cov[z],du[z]);k=px/(.999+np.einsum('ei,ei->e',du[z],px))[:,None]
                self.gain[z]=np.maximum(0,self.gain[z]+k*(dy[z]-pred[z])[:,None])
                self.cov[z]=(self.cov[z]-np.einsum('ei,ej->eij',k,px))/.999
                self.count[z]+=1
                if np.max(np.abs(du[z,:,3]))>1e-5:self.excited[z]+=1
        self.last=f;self.delta=delta.copy();self.pending=None;self.labels+=1

    def predict(self,u,heat,fallback):
        fallback=np.asarray(fallback);ready=(self.count>=48)&(self.excited>=8)
        if self.last is None:return np.stack([fallback,fallback]),np.zeros(self.zones),ready
        delta=self.delta[:,None]+np.einsum('nej,nej->ne',self.gain,self.doses(u,heat)-self.last['u'])
        logits=-(self.loss[:,1:]-self.loss[:,1:].min(axis=1,keepdims=True))/.01
        weights=np.exp(np.maximum(logits,-700));weights/=weights.sum(axis=1,keepdims=True)
        sat=np.sum(weights*delta[:,1:],axis=1)
        spread=np.sqrt(np.sum(weights*(delta[:,1:]-sat[:,None])**2,axis=1))
        result=np.stack([np.where(ready,delta[:,0],fallback),np.where(ready,sat,fallback)])
        return result,spread,ready

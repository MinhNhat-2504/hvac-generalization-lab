"""Online room ARX with observable multi-timescale thermal-history proxies.

No true wall/mass temperatures or rewards are inputs. Filter states are
surrogates, not identified physical wall temperatures or capacitances.
"""
import copy
import numpy as np

FEATURES=('bias','trend','fast_history_gap','slow_history_gap','outside_gap',
          'air_input','reheat_input','flow','flow_trend','fan','occupants_per_zone')


class RoomDynamics:
    def __init__(self,zones,ridge=10.,forgetting=.999):
        self.zones=int(zones);self.ridge=float(ridge);self.forgetting=float(forgetting)
        if self.zones<=0 or self.ridge<=0 or not 0<self.forgetting<=1:raise ValueError('Invalid model settings')
        self.reset()

    def reset(self):
        n,d=self.zones,len(FEATURES)
        self.weights=np.zeros((n,d));self.covariance=np.broadcast_to(np.eye(d)/self.ridge,(n,d,d)).copy()
        self.fast=None;self.slow=None;self.pending=None;self.samples=0

    def observe(self,temperature):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid received temperatures')
        if self.pending is not None:
            x,previous=self.pending;target=t-previous
            px=np.einsum('nij,nj->ni',self.covariance,x)
            gain=px/(self.forgetting+np.einsum('ni,ni->n',x,px))[:,None]
            residual=target-np.einsum('ni,ni->n',self.weights,x)
            self.weights+=gain*residual[:,None]
            cov=(self.covariance-np.einsum('ni,nj->nij',gain,px))/self.forgetting
            self.covariance=(cov+cov.transpose(0,2,1))/2
            # Weak physical sign priors; not proof of counterfactual validity.
            self.weights[:,[2,3,4,5,6]]=np.maximum(0,self.weights[:,[2,3,4,5,6]])
            self.weights[:,1]=np.clip(self.weights[:,1],-.95,.95)
            self.samples+=1;self.pending=None
        if self.fast is None:self.fast=t.copy();self.slow=t.copy()
        else:self.fast=.95*self.fast+.05*t;self.slow=.995*self.slow+.005*t

    def predict(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=self.weights.shape or not np.isfinite(x).all():raise ValueError('Invalid feature frame')
        return np.einsum('ni,ni->n',self.weights,x)

    def queue(self,x,temperature):
        if self.pending is not None:raise ValueError('Previous target has not arrived')
        self.predict(x);self.pending=(np.array(x,copy=True),np.array(temperature,copy=True))

    def forecast(self,extractor,context,temperature,trend,previous_action,candidate,steps=6):
        if self.fast is None:raise ValueError('No received observations')
        t=np.array(temperature,copy=True);slope=np.array(trend,copy=True)
        fast=self.fast.copy();slow=self.slow.copy();out=[]
        # First propagation estimates current physical T from the aged sensor;
        # subsequent propagations use only the known constant candidate.
        for i in range(steps+1):
            command=previous_action if i==0 else candidate
            x=extractor.features(t,slope,fast,slow,context,command)
            slope=self.predict(x);t=t+slope
            if not np.isfinite(t).all() or np.any(t<150) or np.any(t>400):return None
            out.append(t.copy());fast=.95*fast+.05*t;slow=.995*slow+.005*t
        return np.array(out)


class PublicRoomFeatures:
    def __init__(self,base):
        self.base=base;self.zones=[(v,i,a,c) for c in base.ahu_controllers for v,i,a in c['zones']]
        self.positions={v:i for i,(v,_,_,_) in enumerate(self.zones)};self.capacity={}
        self.norms=base.metadata['action_normalization_metadata']
        names=list(base.field_names)
        self.water_sensor=names.index('hws_supply_water_temperature_sensor') if 'hws_supply_water_temperature_sensor' in names else None

    def temperatures(self,obs):return np.array([self.base._denormalize_zone_temp(obs[i]) for _,i,_,_ in self.zones],dtype=float)

    def context(self,obs):
        handlers=[]
        for h,c in enumerate(self.base.ahu_controllers):
            binding=self.base._lift_bindings[h]
            if binding is None:raise ValueError('Required public flow metadata unavailable')
            satnorm,meters,qidx=binding;flow,speed=(float(obs[i]) for i in meters)
            if flow>.01 and .001<speed<=1.0001:self.capacity[h]=flow/speed
            recirc=self.norms.get(c['ahu_id']+'_recirculation_percentage_command')
            if recirc is None:raise ValueError('Public recirculation normalization unavailable')
            handlers.append(dict(h=h,ctrl=c,satnorm=satnorm,recircnorm=recirc,
                positions=[self.positions[v] for v,_,_ in c['zones']],maximum=np.asarray([obs[i] for i in qidx],dtype=float),
                capacity=self.capacity.get(h,float('inf')),outside=float(obs[c['oat_idx']])))
        return dict(handlers=handlers,occupants=float(obs[self.base.occupancy_idx]),
            water=float(obs[self.water_sensor]) if self.water_sensor is not None else None)

    def features(self,temperature,trend,fast,slow,context,action):
        t=np.asarray(temperature);trend=np.asarray(trend);n=len(t)
        cont,disc=action['continuous_action'],action['discrete_action'];x=np.zeros((n,len(FEATURES)))
        water=context['water']
        if water is None:
            water=self.base.native(self.norms['supply_water_temperature_setpoint'],float(cont[self.base.water_temp_idx]))
        for handler in context['handlers']:
            c=handler['ctrl'];idx=handler['positions'];fan=float(disc[c['run_discrete_idx']])
            sat=self.base.native(handler['satnorm'],float(cont[c['temp_idx']]))
            pressure=self.base.native_pressure(handler['h'],float(cont[c['pressure_idx']]))
            dampers=np.array([max(self.base.damper_floor,(float(cont[a['supply_air_damper_percentage_command']])+1)/2) for _,_,a in c['zones']])
            q=fan*dampers*handler['maximum']*np.sqrt(pressure/self.base.flow_design_pressure_pa)
            if q.sum()>0:q*=min(1.,handler['capacity']/q.sum())
            recirc=self.base.native(handler['recircnorm'],float(cont[c['recirc_idx']]))
            returned=float(q@t[idx]/q.sum()) if q.sum()>0 else float(np.mean(t[idx]))
            supply=min(sat,recirc*returned+(1-recirc)*handler['outside'])
            for j,z in enumerate(idx):
                a=c['zones'][j][2];valve=(float(cont[a['reheat_valve_percentage_command']])+1)/2
                heat=q[j]*valve*float(disc[self.base.water_discrete_idx])*max(water-t[z],0)/50
                x[z]=[1.,np.clip(trend[z],-2,2),(fast[z]-t[z])/3,(slow[z]-t[z])/3,
                    (handler['outside']-t[z])/20,q[j]*(supply-t[z])/10,heat,q[j],q[j]*np.clip(trend[z],-2,2),fan,
                    context['occupants']/max(1,n)/10]
        if not np.isfinite(x).all():raise ValueError('Nonfinite public model features')
        return x

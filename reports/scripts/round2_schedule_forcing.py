"""Learn a public comfort-mode forcing term without changing old input gains."""
import numpy as np
from round2_anchored_forcing import AnchoredForcing
from round2_direct_forcing import INPUT_COLUMNS


class ScheduleForcing:
    def __init__(self,zones):
        self.zones=zones;self.base=AnchoredForcing(zones);self.reset()

    def reset(self):
        self.base.reset();self.coefficient=np.zeros(self.zones);self.covariance=np.full(self.zones,10.)
        self.pending_mode=None;self.realised_mode=None;self.events=0

    def observe(self,t):
        t=np.asarray(t,dtype=float);model=self.base
        # Use gains available BEFORE this label updates the inherited learner.
        old_gain=model.gain.copy();old_delta=model.previous_delta;old_u=model.previous_u
        pending=model.frames[-1] if model.pending else None
        model.observe(t)
        if pending is not None:
            if old_delta is not None and self.realised_mode is not None:
                dm=self.pending_mode-self.realised_mode
                if dm:
                    residual=(t-pending['temperature'])-old_delta-np.einsum('ni,ni->n',old_gain,pending['u']-old_u)
                    px=self.covariance*dm;k=px/(.999+dm*px)
                    self.coefficient=np.maximum(0,self.coefficient+k*(residual-self.coefficient*dm))
                    self.covariance=(self.covariance-k*px)/.999;self.events+=1
            self.realised_mode=self.pending_mode
            self.pending_mode=None

    def queue(self,x,t,interval_mode):
        if interval_mode not in (0,1):raise ValueError('Mode must be public binary flag')
        self.base.queue(x,t);self.pending_mode=int(interval_mode)

    def forecast(self,extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode,enabled=True):
        if not enabled:return self.base.forecast(extractor,context,t,b,previous,candidate,horizon)
        if age_mode not in (0,1) or current_mode not in (0,1):raise ValueError('Invalid public mode')
        v=np.array(t,dtype=float,copy=True);forcing=self.base.background(b,horizon)/horizon
        old_mode=age_mode if self.realised_mode is None else self.realised_mode;out=[]
        for j in range(horizon):
            a=previous if j==0 else candidate;mode=age_mode if j==0 else current_mode
            x=extractor.features(v,np.zeros_like(v),v,v,context,a)
            v=v+forcing+np.einsum('ni,ni->n',self.base.gain,x[:,INPUT_COLUMNS])+self.coefficient*(mode-old_mode)
            if not np.isfinite(v).all() or np.any(v<150) or np.any(v>400):raise ValueError('Unclipped schedule forecast diverged')
            out.append(v.copy())
        return np.array(out)

"""Directional event learning and explicit separation of background/action heads."""
import numpy as np
from round2_schedule_forcing import ScheduleForcing
from round2_direct_forcing import INPUT_COLUMNS


class DirectionalHeads(ScheduleForcing):
    def reset(self):
        super().reset()
        self.directional_coefficient={k:np.zeros(self.zones) for k in ('on','off')}
        self.directional_covariance={k:np.full(self.zones,10.) for k in ('on','off')}
        self.directional_events=dict(on=0,off=0)

    def observe(self,t):
        t=np.asarray(t,dtype=float);m=self.base;event=None
        if m.pending and m.previous_delta is not None and self.realised_mode is not None:
            dm=self.pending_mode-self.realised_mode
            if dm:
                f=m.frames[-1]
                residual=t-f['temperature']-m.previous_delta-np.einsum('ni,ni->n',m.gain,f['u']-m.previous_u)
                event=('on' if dm>0 else 'off',residual*dm)
        # Retain the complete shared learner as a paired control, unchanged.
        super().observe(t)
        if event is not None:
            direction,label=event;cov=self.directional_covariance[direction]
            gain=cov/(.999+cov);coefficient=self.directional_coefficient[direction]
            self.directional_coefficient[direction]=np.maximum(0,coefficient+gain*(label-coefficient))
            self.directional_covariance[direction]=(cov-gain*cov)/.999
            self.directional_events[direction]+=1

    def directional_forecast(self,extractor,context,t,b,previous,candidate,horizon,age_mode,current_mode):
        if age_mode not in (0,1) or current_mode not in (0,1):raise ValueError('Invalid public mode')
        v=np.array(t,dtype=float,copy=True);forcing=self.base.background(b,horizon)/horizon
        oldmode=age_mode if self.realised_mode is None else self.realised_mode;out=[]
        for j in range(horizon):
            a=previous if j==0 else candidate;mode=age_mode if j==0 else current_mode;dm=mode-oldmode
            effect=np.zeros(self.zones) if not dm else self.directional_coefficient['on' if dm>0 else 'off']*dm
            x=extractor.features(v,np.zeros_like(v),v,v,context,a)
            v=v+forcing+np.einsum('ni,ni->n',self.base.gain,x[:,INPUT_COLUMNS])+effect
            if not np.isfinite(v).all() or np.any(v<150) or np.any(v>400):raise ValueError('Unclipped directional forecast diverged')
            out.append(v.copy())
        return np.array(out)

    def separated_forecast(self,extractor,context,t,b,previous,reference,candidate,horizon,age_mode,current_mode,directional=True):
        if directional:
            background=self.directional_forecast(extractor,context,t,b,previous,reference,horizon,age_mode,current_mode)
        else:
            background=super().forecast(extractor,context,t,b,previous,reference,horizon,age_mode,current_mode)
        oldreference=self.base.forecast(extractor,context,t,b,previous,reference,horizon)
        oldcandidate=self.base.forecast(extractor,context,t,b,previous,candidate,horizon)
        result=background+(oldcandidate-oldreference)
        if not np.isfinite(result).all() or np.any(result<150) or np.any(result>400):raise ValueError('Unclipped separated forecast diverged')
        return result

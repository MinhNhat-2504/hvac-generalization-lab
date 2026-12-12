"""Delayed public-only residual curves by mode direction, event age and horizon."""
import copy
import numpy as np
from round2_direct_forcing import INPUT_COLUMNS


def advance(extractor,t,context,action,gain,forcing):
    x=extractor.features(t,np.zeros_like(t),t,t,context,action)
    value=t+forcing+np.einsum('ni,ni->n',gain,x[:,INPUT_COLUMNS])
    if not np.isfinite(value).all() or np.any(value<150) or np.any(value>400):raise ValueError('Unclipped residual baseline diverged')
    return value


def baseline_path(extractor,current,past,t,previous,reference,gain,forcing,horizon):
    value=np.array(t,dtype=float,copy=True);out=[]
    for j in range(horizon):
        value=advance(extractor,value,past if j==0 else current,previous if j==0 else reference,gain,forcing)
        out.append(value.copy())
    return np.array(out)


class HorizonResidual:
    def __init__(self,zones):self.zones=int(zones);self.reset()

    def reset(self):
        self.weights=np.zeros((2,7,7,self.zones));self.covariance=np.full_like(self.weights,10.)
        self.counts=np.zeros((2,7,7),dtype=int);self.pending=[];self.labels=[]
        self.mode=None;self.event_origin=None;self.direction=None;self.index=None;self.observed_index=None

    def set_frame(self,index,mode):
        if mode not in (0,1):raise ValueError('Mode must be public binary flag')
        if self.index==index:
            if self.mode!=mode:raise ValueError('Mode changed within decision')
            return
        if self.index is not None and index!=self.index+1:raise ValueError('Skipped public mode frame')
        if self.mode is not None and mode!=self.mode:
            self.event_origin=index;self.direction=0 if mode else 1
            # An intervening mode switch invalidates old constant-mode labels.
            self.pending=[]
        self.mode=int(mode);self.index=index

    def tag(self):
        if self.event_origin is None:return None
        age=self.index-self.event_origin
        return (self.direction,age) if 0<=age<7 else None

    def observe(self,t,index):
        t=np.asarray(t,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid received temperature')
        if self.observed_index is not None and index!=self.observed_index+1:raise ValueError('Duplicate or skipped target')
        self.observed_index=index;remaining=[]
        for record in self.pending:
            if record['label_index']!=index:raise ValueError('Unavailable or repeated delayed label')
            direction,age=record['tag'];h=record['h'];residual=t-record['prediction']
            cov=self.covariance[direction,age,h-1];k=cov/(.999+cov)
            self.weights[direction,age,h-1]+=k*(residual-self.weights[direction,age,h-1])
            self.covariance[direction,age,h-1]=(cov-k*cov)/.999;self.counts[direction,age,h-1]+=1
            self.labels.append(dict(origin=record['origin'],label_index=index,direction=direction,age=age,horizon=h,residual=residual.tolist()))
            if h<7:record['label_index']=None;remaining.append(record)
        self.pending=remaining

    def queue(self,extractor,current,past,t,previous,gain,forcing,index):
        if index!=self.index or index!=self.observed_index:raise ValueError('Origin must use current received frame')
        for record in self.pending:
            if record['label_index'] is not None:raise ValueError('Previous target not consumed')
            record['prediction']=advance(extractor,record['prediction'],record['context'],previous,record['gain'],record['forcing'])
            record['h']+=1;record['label_index']=index+1
        tag=self.tag()
        if tag is not None:
            self.pending.append(dict(origin=index,tag=tag,h=1,label_index=index+1,
                prediction=advance(extractor,np.array(t,copy=True),past,previous,gain,forcing),
                context=copy.deepcopy(current),gain=np.array(gain,copy=True),forcing=np.array(forcing,copy=True)))

    def correction(self,horizon,kind='curve'):
        if not 1<=horizon<=7:raise ValueError('Only horizons1..7')
        out=np.zeros((horizon,self.zones));tag=self.tag()
        if tag is None or kind=='baseline':return out
        direction,age=tag
        if kind=='age_only':return np.tile(self.weights[direction,age,0],(horizon,1))
        if kind!='curve':raise ValueError('Unknown fixed ablation')
        return self.weights[direction,age,:horizon].copy()

    def forecast(self,model,extractor,current,past,t,b,previous,reference,candidate,horizon,kind='curve'):
        forcing=model.base.background(b,horizon)/horizon
        background=baseline_path(extractor,current,past,t,previous,reference,model.base.gain,forcing,horizon)
        oldreference=model.base.forecast(extractor,current,t,b,previous,reference,horizon)
        oldcandidate=model.base.forecast(extractor,current,t,b,previous,candidate,horizon)
        result=background+self.correction(horizon,kind)+(oldcandidate-oldreference)
        if not np.isfinite(result).all() or np.any(result<150) or np.any(result>400):raise ValueError('Unclipped horizon forecast diverged')
        return result

"""Delayed history-conditioned baseline residual, separate from event residual."""
import copy
import numpy as np
from round2_horizon_residual import advance,baseline_path


def history_features(b):
    b=np.asarray(b,dtype=float)
    if b.ndim!=2 or b.shape[1]!=8 or not np.isfinite(b).all():raise ValueError('Invalid public background features')
    # Same scales as the inherited features, no private mass or fitted scaling.
    return np.column_stack([np.ones(len(b)),b[:,1:4]])


class HistoryBackground:
    def __init__(self,zones):self.zones=int(zones);self.reset()

    def reset(self):
        n=self.zones;self.weights=np.zeros((7,n,4));self.cov=np.tile(np.eye(4)/10.,(7,n,1,1));self.counts=np.zeros(7,dtype=int)
        self.mode_weights=np.zeros((2,7,7,n));self.mode_cov=np.full_like(self.mode_weights,10.);self.mode_counts=np.zeros((2,7,7),dtype=int)
        self.pending=[];self.mode=None;self.event_origin=None;self.direction=None;self.index=None;self.received=None
        self.background_labels=[];self.event_labels=[]

    def observe(self,t,index):
        t=np.asarray(t,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid received T')
        if self.received is not None:raise ValueError('Previous received frame not consumed')
        if self.index is not None and index!=self.index+1:raise ValueError('Skipped/duplicate observation')
        self.received=(index,t.copy())

    def tag(self):
        if self.event_origin is None:return None
        age=self.index-self.event_origin
        return (self.direction,age) if 0<=age<7 else None

    def set_frame(self,index,mode):
        if self.index==index:
            if mode!=self.mode:raise ValueError('Mode changed within frame')
            return
        if mode not in (0,1) or self.received is None or self.received[0]!=index:raise ValueError('Mode must accompany received label')
        if self.mode is not None and mode!=self.mode:self.event_origin=index;self.direction=0 if mode else 1
        self.mode=int(mode);self.index=index;t=self.received[1];remaining=[]
        for r in self.pending:
            # Drop before learning: labels that cross a public mode change
            # must not leak the transition into the stable-history head.
            if r['mode']!=mode:continue
            if r['label_index']!=index:raise ValueError('Delayed label unavailable')
            h=r['h']-1;y=t-r['prediction']
            if r['tag'] is None:
                x=r['x'];px=np.einsum('nij,nj->ni',self.cov[h],x);k=px/(.999+np.einsum('ni,ni->n',x,px))[:,None]
                self.weights[h]+=k*(y-np.einsum('ni,ni->n',self.weights[h],x))[:,None]
                cov=(self.cov[h]-np.einsum('ni,nj->nij',k,px))/.999;self.cov[h]=(cov+cov.transpose(0,2,1))/2;self.counts[h]+=1
                self.background_labels.append(dict(origin=r['origin'],label_index=index,horizon=h+1,x=x.copy(),residual=y.copy()))
            else:
                direction,age=r['tag'];residual=y-r['background'][h];cov=self.mode_cov[direction,age,h];k=cov/(.999+cov)
                self.mode_weights[direction,age,h]+=k*(residual-self.mode_weights[direction,age,h]);self.mode_cov[direction,age,h]=(cov-k*cov)/.999;self.mode_counts[direction,age,h]+=1
                self.event_labels.append(dict(origin=r['origin'],label_index=index,horizon=h+1,direction=direction,age=age,
                    baseline_residual=y.tolist(),background=r['background'][h].tolist(),residual=residual.tolist()))
            if h<6:r['label_index']=None;remaining.append(r)
        self.pending=remaining;self.received=None

    def background(self,x,horizon):
        value=np.einsum('hni,ni->hn',self.weights[:horizon],x)
        return np.where((self.counts[:horizon]>=48)[:,None],value,0.)

    def queue(self,e,current,past,t,previous,gain,forcing,b,index):
        if index!=self.index or self.received is not None:raise ValueError('Unprocessed origin frame')
        for r in self.pending:
            if r['label_index'] is not None:raise ValueError('Unconsumed label')
            r['prediction']=advance(e,r['prediction'],r['context'],previous,r['gain'],r['forcing']);r['h']+=1;r['label_index']=index+1
        x=history_features(b)
        self.pending.append(dict(origin=index,mode=self.mode,tag=self.tag(),h=1,label_index=index+1,
            prediction=advance(e,np.array(t,copy=True),past,previous,gain,forcing),context=copy.deepcopy(current),
            gain=np.array(gain,copy=True),forcing=np.array(forcing,copy=True),x=x.copy(),background=self.background(x,7).copy()))

    def forecast(self,model,e,current,past,t,b,previous,reference,candidate,horizon,include_mode=True):
        forcing=model.base.background(b,horizon)/horizon
        path=baseline_path(e,current,past,t,previous,reference,model.base.gain,forcing,horizon)
        history=self.background(history_features(b),horizon);tag=self.tag();event=np.zeros_like(history)
        if include_mode and tag is not None:event=self.mode_weights[tag[0],tag[1],:horizon]
        response=model.base.forecast(e,current,t,b,previous,candidate,horizon)-model.base.forecast(e,current,t,b,previous,reference,horizon)
        value=path+history+event+response
        if not np.isfinite(value).all() or np.any(value<150) or np.any(value>400):raise ValueError('Unclipped history forecast diverged')
        return value

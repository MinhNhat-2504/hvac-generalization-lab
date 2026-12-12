"""State-partitioned background and public-dose residual dynamics, shadow only."""
import numpy as np


def arrival_projection(value,history,mode,guard):
    # A public reference envelope is not a comfort guarantee or target oracle.
    return np.where(np.asarray(guard)[:,None],np.minimum(np.maximum(value,np.minimum(history,mode)),np.maximum(history,mode)),value)


class ThermalResidual:
    def __init__(self,regions,partitioned=True,response=True):
        self.regions=int(regions);self.partitioned=bool(partitioned);self.response=bool(response);self.reset()

    def reset(self):
        self.dimension=(16 if self.partitioned else 4)+(5 if self.response else 0)
        self.weights=np.zeros((self.regions,self.dimension))
        self.cov=np.tile(np.eye(self.dimension)/10,(self.regions,1,1))
        self.count=np.zeros((self.regions,4),dtype=int);self.pending=None;self.index=None

    def observe(self,temperature,index):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.regions,) or not np.isfinite(t).all():raise ValueError('Invalid public sensor')
        if self.index is not None and index!=self.index+1:raise ValueError('Nonsequential label')
        if self.pending is not None:
            origin,x,baseline,regime,learnable=self.pending
            if index!=origin+1:raise ValueError('Unavailable delayed label')
            ids=np.flatnonzero(learnable)
            if len(ids):
                xx=x[ids];px=np.einsum('nij,nj->ni',self.cov[ids],xx)
                gain=px/(.999+np.einsum('ni,ni->n',xx,px))[:,None]
                residual=t[ids]-baseline[ids]-np.einsum('ni,ni->n',self.weights[ids],xx)
                self.weights[ids]+=gain*residual[:,None]
                c=(self.cov[ids]-np.einsum('ni,nj->nij',gain,px))/.999
                self.cov[ids]=(c+c.transpose(0,2,1))/2
                self.count[ids,regime[ids] if self.partitioned else 0]+=1
            self.pending=None
        self.index=int(index)

    def features(self,background,thermal,regime):
        b=np.asarray(background,dtype=float);u=np.asarray(thermal,dtype=float);r=np.asarray(regime,dtype=int)
        if b.shape!=(self.regions,4) or u.shape!=(self.regions,5) or r.shape!=(self.regions,) or np.any((r<0)|(r>3)):
            raise ValueError('Invalid public design')
        x=np.zeros((self.regions,self.dimension))
        if self.partitioned:
            for state in range(4):x[:,state*4:(state+1)*4]=b*(r==state)[:,None]
        else:x[:,:4]=b
        if self.response:x[:,-5:]=u
        if not np.isfinite(x).all():raise ValueError('Nonfinite design')
        return x

    def predict(self,background,thermal,regime,baseline,fallback):
        x=self.features(background,thermal,regime)
        r=np.asarray(regime,dtype=int) if self.partitioned else np.zeros(self.regions,dtype=int)
        ready=self.count[np.arange(self.regions),r]>=48
        correction=np.einsum('ni,ni->n',self.weights,x)
        value=np.where(ready,np.asarray(baseline)+correction,np.asarray(fallback))
        if not np.isfinite(value).all() or np.any(value<150) or np.any(value>400):raise ValueError('Unclipped thermal residual diverged')
        return value,ready

    def queue(self,background,thermal,regime,baseline,learnable,index):
        if self.index!=index or self.pending is not None:raise ValueError('Observation not consumed')
        x=self.features(background,thermal,regime)
        self.pending=(int(index),x.copy(),np.array(baseline,copy=True),np.array(regime,copy=True),np.array(learnable,dtype=bool,copy=True))

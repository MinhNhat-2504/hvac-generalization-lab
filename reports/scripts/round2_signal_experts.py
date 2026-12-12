"""Causal readout of independent bank/trend/persistence forecasts.

Fixed per-region normalized prequential absolute-loss scores. No gain fitting,
regime hand-off, temperature-target oracle or action interface.
"""
import numpy as np


class SignalExperts:
    def __init__(self,regions):
        self.regions=int(regions)
        if self.regions<1:raise ValueError('No regions')
        self.reset()

    def reset(self):
        self.loss=np.zeros((self.regions,3));self.scale=np.full(self.regions,.01)
        self.samples=0;self.pending=None;self.received_index=None

    def observe(self,temperature,index):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.regions,) or not np.isfinite(t).all():raise ValueError('Invalid received sensor')
        if self.received_index is not None and index!=self.received_index+1:raise ValueError('Skipped/duplicate observation')
        if self.pending is not None:
            origin,pred=self.pending
            if index!=origin+1:raise ValueError('Target is not the next received observation')
            error=abs(pred-t[:,None]);normalizer=np.maximum(self.scale,.01)
            self.loss=.99*self.loss+.01*np.minimum(error/normalizer[:,None],10.)
            self.scale=.99*self.scale+.01*error[:,0]  # update AFTER normalization
            self.samples+=1;self.pending=None
        self.received_index=int(index)

    def predict(self,experts):
        p=np.asarray(experts,dtype=float)
        if p.shape!=(self.regions,3) or not np.isfinite(p).all():raise ValueError('Invalid component forecasts')
        if self.samples<48:
            w=np.zeros_like(p);w[:,0]=1.;return p[:,0].copy(),w
        logits=-(self.loss-self.loss.min(axis=1,keepdims=True))/.25
        w=np.exp(np.maximum(logits,-700));w/=w.sum(axis=1,keepdims=True)
        return p[:,0]+np.sum(w*(p-p[:,0:1]),axis=1),w

    def queue(self,experts,index):
        if self.pending is not None:raise ValueError('Pending target not received')
        if self.received_index!=index:raise ValueError('Receive public observation before predicting/queuing')
        p=np.asarray(experts,dtype=float);self.predict(p)
        self.pending=(int(index),p.copy())

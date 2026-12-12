"""Causal channel alignment and one fixed public-only occupancy extrapolator."""
import copy
import numpy as np


class ChannelHistory:
    def __init__(self):self.previous=None

    def reset(self):self.previous=None

    def receive(self,current):
        # Room y[t] is T[t-1]. To reconstruct T[t], the previous command acts
        # with weather/water known at t-1, but occupancy for [t-1,t) arrives now.
        aligned=copy.deepcopy(current)
        if self.previous is not None:
            aligned['water']=self.previous['water']
            for now,old in zip(aligned['handlers'],self.previous['handlers']):
                now['outside']=old['outside']
        self.previous=copy.deepcopy(current)
        return aligned


class ArrivalTrend:
    def __init__(self):self.values=[]

    def reset(self):self.values=[]

    def receive(self,count):
        count=float(count)
        if not np.isfinite(count) or count<0:raise ValueError('Invalid public occupancy')
        self.values.append(count);self.values=self.values[-4:]

    def forecast(self):
        if not self.values:raise ValueError('No public headcount')
        latest=self.values[-1]
        slope=0. if len(self.values)<2 else (latest-self.values[0])/(len(self.values)-1)
        last=0. if len(self.values)<2 else latest-self.values[-2]
        h=np.arange(1,7)
        return np.stack([np.full(6,latest),np.maximum(0,latest+h*last),np.maximum(0,latest+h*slope)])

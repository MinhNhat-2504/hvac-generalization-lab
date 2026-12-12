"""Input-side regime labels, aligned to the command explaining an aged sensor."""
import numpy as np

FAN_NAMES=('off_steady','on_entry_30min','on_steady','off_entry_30min')
MODE_NAMES=('fan_off','cooling_only_proxy','reheat_only_proxy','cooling_reheat_proxy','neutral_warm_air_proxy')


class RegimeLabels:
    def __init__(self):self.previous=None;self.age=None

    def update(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=11 or not np.isfinite(x).all():raise ValueError('Invalid public feature frame')
        fan=x[:,9]>.5
        if self.previous is None:self.age=np.ones(len(fan),dtype=int)
        else:self.age=np.where(fan==self.previous,self.age+1,1)
        state=np.where(fan,np.where(self.age<=6,1,2),np.where(self.age<=6,3,0))
        flow=x[:,7];gap=np.divide(10*x[:,5],flow,out=np.zeros_like(flow),where=flow>1e-8)
        cool=fan & (flow>1e-8) & (gap<-.2)
        heat=fan & (x[:,6]>1e-5)
        mode=np.where(~fan,0,np.where(cool & heat,3,np.where(cool,1,np.where(heat,2,4))))
        self.previous=fan.copy()
        return state.astype(np.int8),mode.astype(np.int8),self.age.copy(),gap

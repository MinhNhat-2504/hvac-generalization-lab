"""Increment-only reheat residual; the frozen background is never refitted."""
import numpy as np


def heat_history(dose,raw):
    water=np.asarray(dose)[:,:,0,3]
    raw=np.asarray(raw)
    # Both are public input proxies, not measured heat or identified coil laws.
    capacity=np.where((raw[:,:,0]>0)&(raw[:,:,1]>0),raw[:,:,0]*np.maximum(raw[:,:,3]-raw[:,:,2],0)/50,0)
    current=np.stack([water,capacity],axis=-1)
    out=np.zeros(current.shape[:2]+(6,))
    out[:,:,:2]=current;out[1:,:,2:4]=current[:-1];out[2:,:,4:6]=current[:-2]
    if not np.isfinite(out).all():raise ValueError('Invalid public heat history')
    return out


class ReheatIncrement:
    def __init__(self,regions,differenced=True):
        self.regions=int(regions);self.differenced=bool(differenced);self.reset()

    def reset(self):
        self.weights=np.zeros((self.regions,9));self.cov=np.tile(np.eye(9)/.1,(self.regions,1,1))
        self.count=np.zeros(self.regions,dtype=int);self.excited=np.zeros(self.regions,dtype=int)
        self.pending=None;self.previous=None;self.index=None

    def observe(self,temperature,index):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.regions,) or not np.isfinite(t).all():raise ValueError('Invalid received label')
        if self.index is not None and index!=self.index+1:raise ValueError('Nonsequential label')
        if self.pending is not None:
            origin,x,base,stratum,learnable=self.pending
            if index!=origin+1:raise ValueError('Label not arrived')
            residual=t-base
            if self.previous is not None:
                oldx,oldresidual,oldstratum,oldlearnable=self.previous
                eligible=learnable&oldlearnable&np.all(stratum==oldstratum,axis=1)
                dx=x-oldx;dy=residual-oldresidual
                update_x=dx if self.differenced else x
                update_y=dy if self.differenced else residual
                ids=np.flatnonzero(eligible)
                if len(ids):
                    z=update_x[ids];px=np.einsum('nij,nj->ni',self.cov[ids],z)
                    gain=px/(.999+np.einsum('ni,ni->n',z,px))[:,None]
                    error=update_y[ids]-np.einsum('ni,ni->n',self.weights[ids],z)
                    self.weights[ids]+=gain*error[:,None]
                    c=(self.cov[ids]-np.einsum('ni,nj->nij',gain,px))/.999
                    self.cov[ids]=(c+c.transpose(0,2,1))/2;self.count[ids]+=1
                    self.excited[ids]+=(np.max(abs(dx[ids,3:]),axis=-1)>1e-5).astype(int)
            self.previous=(x.copy(),residual.copy(),stratum.copy(),learnable.copy());self.pending=None
        self.index=int(index)

    def predict(self,heat):
        h=np.asarray(heat,dtype=float)
        if h.shape!=(self.regions,6) or not np.isfinite(h).all():raise ValueError('Invalid public heat features')
        active=np.any(h!=0,axis=-1);ready=(self.count>=48)&(self.excited>=8)
        correction=np.where(active&ready,np.einsum('ni,ni->n',self.weights[:,3:],h),0.)
        if not np.isfinite(correction).all():raise ValueError('Nonfinite correction')
        return correction,ready,active

    def queue(self,nuisance,heat,base,stratum,learnable,index):
        if self.index!=index or self.pending is not None:raise ValueError('Unconsumed label')
        x=np.concatenate([np.asarray(nuisance),np.asarray(heat)],axis=-1)
        if x.shape!=(self.regions,9) or not np.isfinite(x).all() or np.shape(stratum)!=(self.regions,3):raise ValueError('Invalid public design')
        self.pending=(int(index),x.copy(),np.array(base,copy=True),np.array(stratum,copy=True),np.array(learnable,dtype=bool,copy=True))

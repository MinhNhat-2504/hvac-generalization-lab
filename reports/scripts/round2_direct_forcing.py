"""Causal direct-horizon background forcing with differenced input-gain RLS.

Past realised input sums are used only when their delayed target arrives.
Forecast inputs use public sensors/commands and projected temperatures only.
No private state, branch outcome, fitted per-building constant or reward input.
"""
from collections import deque
import numpy as np

INPUT_COLUMNS=(5,6,4,10)  # air, reheat, outside gap, public occupancy
BACKGROUND=('bias','trend','fast_gap','slow_gap','outside_gap','fan','occupants','occupant_change')


class DirectForcing:
    def __init__(self,zones):
        self.zones=int(zones)
        if self.zones<1:raise ValueError('No sensing regions')
        self.reset()

    def reset(self):
        n=self.zones;self.gain=np.zeros((n,4));self.gain_cov=np.tile(np.eye(4)/.1,(n,1,1))
        self.excitation=np.zeros((n,4));self.gain_samples=0
        self.bg={h:dict(cov=np.tile(np.eye(8)/10,(n,1,1)),xy=np.zeros((n,8)),xu=np.zeros((n,8,4)),samples=0) for h in (1,7)}
        self.frames=deque(maxlen=7);self.pending=False;self.previous_delta=None;self.previous_u=None;self.latest_b=None;self.latest_t=None

    def background_features(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(self.zones,11) or not np.isfinite(x).all():raise ValueError('Invalid public feature frame')
        change=np.zeros(self.zones) if not self.frames else x[:,10]-self.frames[-1]['u'][:,3]
        return np.column_stack([np.ones(self.zones),x[:,1],x[:,2],x[:,3],x[:,4],x[:,9],x[:,10],change])

    def observe(self,temperature):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid received temperature')
        if not self.pending:return
        frame=self.frames[-1];delta=t-frame['temperature'];u=frame['u'];forget=.999
        if self.previous_delta is not None:
            du=u-self.previous_u;target=delta-self.previous_delta
            px=np.einsum('nij,nj->ni',self.gain_cov,du);gain=px/(forget+np.einsum('ni,ni->n',du,px))[:,None]
            self.gain+=gain*(target-np.einsum('ni,ni->n',self.gain,du))[:,None]
            self.gain=np.maximum(self.gain,0)
            cov=(self.gain_cov-np.einsum('ni,nj->nij',gain,px))/forget
            self.gain_cov=(cov+cov.transpose(0,2,1))/2
            self.excitation+=du**2;self.gain_samples+=1
        frames=list(self.frames)
        for h,state in self.bg.items():
            if len(frames)<h:continue
            origin=frames[-h];b=origin['background'];target=t-origin['temperature']
            dose=sum((f['u'] for f in frames[-h:]),np.zeros_like(u))
            px=np.einsum('nij,nj->ni',state['cov'],b);gain=px/(forget+np.einsum('ni,ni->n',b,px))[:,None]
            cov=(state['cov']-np.einsum('ni,nj->nij',gain,px))/forget
            state['cov']=(cov+cov.transpose(0,2,1))/2
            state['xy']=forget*state['xy']+b*target[:,None]
            state['xu']=forget*state['xu']+np.einsum('ni,nj->nij',b,dose)
            state['samples']+=1
        self.previous_delta=delta.copy();self.previous_u=u.copy();self.pending=False

    def queue(self,x,temperature):
        if self.pending:raise ValueError('Pending target cannot be overwritten')
        t=np.asarray(temperature,dtype=float)
        if t.shape!=(self.zones,) or not np.isfinite(t).all():raise ValueError('Invalid queued temperature')
        b=self.background_features(x)
        self.frames.append(dict(background=b.copy(),u=np.array(x[:,INPUT_COLUMNS],copy=True),temperature=t.copy()))
        self.latest_b=b.copy();self.latest_t=t.copy();self.pending=True

    def background(self,b,horizon):
        if horizon not in self.bg:raise ValueError('Only locked horizons1and7')
        state=self.bg[horizon]
        if state['samples']<48:return np.zeros(self.zones)
        # Recompute past residual normal equations under CURRENT identified gains.
        rhs=state['xy']-np.einsum('nij,nj->ni',state['xu'],self.gain)
        beta=np.einsum('nij,nj->ni',state['cov'],rhs)
        return np.einsum('ni,ni->n',beta,b)

    def forecast(self,extractor,context,temperature,b,previous_action,candidate,horizon):
        t=np.array(temperature,dtype=float,copy=True);forcing=self.background(b,horizon)/horizon;out=[]
        if t.shape!=(self.zones,) or b.shape!=(self.zones,8):raise ValueError('Forecast dimensions differ')
        for step in range(horizon):
            action=previous_action if step==0 else candidate
            x=extractor.features(t,np.zeros_like(t),t,t,context,action)
            u=x[:,INPUT_COLUMNS];t=t+forcing+np.einsum('ni,ni->n',self.gain,u)
            if not np.isfinite(t).all() or np.any(t<150) or np.any(t>400):raise ValueError('Unclipped forecast diverged')
            out.append(t.copy())
        return np.array(out)

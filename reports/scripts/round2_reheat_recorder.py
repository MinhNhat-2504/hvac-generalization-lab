"""Read-only learner instrumentation, no changes to native update/readout."""
import numpy as np
from round2_online_reheat import OnlineReheat


class RecordedReheat(OnlineReheat):
    def __init__(self,zones):
        super().__init__(zones);self.records=[];self.cov_snapshots=[]

    def queue(self,t,u,heat,stratum,index):
        # Save copies only; never substitute features/gains/predictions.
        dose=self.doses(u,heat)
        valid=self.last is not None
        delta=np.zeros((self.zones,22)) if not valid else self.delta[:,None]+np.einsum('nej,nej->ne',self.gain,dose-self.last['u'])
        logits=-(self.loss[:,1:]-self.loss[:,1:].min(axis=1,keepdims=True))/.01
        weights=np.exp(np.maximum(logits,-700));weights/=weights.sum(axis=1,keepdims=True)
        record=dict(index=int(index),temperature=np.array(t,copy=True),dose=dose.copy(),stratum=np.array(stratum,copy=True),
            origin_gain=self.gain.copy(),origin_loss=self.loss.copy(),expert_temperature=np.array(t)[:,None]+delta,
            weights=weights.copy(),expert_valid=valid,label_index=-1,label_temperature=np.zeros(self.zones),
            eligible=np.zeros(self.zones,dtype=bool),raw=None,background=None)
        super().queue(t,u,heat,stratum,index)
        self.records.append(record)
        if index in (288,576,864,1151):self.cov_snapshots.append((int(index),self.cov.copy()))

    def observe(self,t,index):
        pending=self.pending
        eligible=None if pending is None or self.last is None else np.all(pending['stratum']==self.last['stratum'],axis=1)
        super().observe(t,index)
        if pending is not None:
            record=self.records[-1]
            if record['index']!=index-1:raise ValueError('Recorder label origin differs')
            record['label_index']=int(index);record['label_temperature']=np.array(t,copy=True)
            if eligible is not None:record['eligible']=eligible.copy()


def conditional_design(heat,nuisance):
    """Scale-invariant conditional shape geometry; descriptive on these rows.

    Low joint rank alone does not prove discrete thresholds indistinguishable.
    Near proportional columns identify compensating gain/shape pairs only in
    this working linear readout and observed design, not in future excitation.
    """
    h=np.asarray(heat,dtype=float);x=np.asarray(nuisance,dtype=float)
    if h.ndim!=2 or x.ndim!=2 or len(h)!=len(x) or not np.isfinite(h).all() or not np.isfinite(x).all():raise ValueError('Invalid design')
    if len(h)<max(48,2*(x.shape[1]+1)):return dict(status='insufficient_rows',rows=len(h))
    h=h-h.mean(axis=0);x=x-x.mean(axis=0)
    hs=np.linalg.norm(h,axis=0);xs=np.linalg.norm(x,axis=0);active=hs>1e-10
    if not active.any():return dict(status='no_shape_excitation',rows=len(h))
    h=h[:,active]/hs[active];x=x[:,xs>1e-10]/xs[xs>1e-10]
    coef,_,rank,_=np.linalg.lstsq(x,h,rcond=1e-10);r=h-x@coef
    energy=np.sum(r*r,axis=0);rs=np.sqrt(energy);informative=rs>1e-8
    normalized=r[:,informative]/rs[informative]
    singular=np.linalg.svd(normalized,compute_uv=False) if informative.any() else np.array([])
    correlation=normalized.T@normalized
    pairs=int(np.sum(np.triu(correlation>1-1e-8,1)))
    return dict(status='descriptive_conditional_design',rows=len(h),excited_shapes=int(active.sum()),
        nuisance_rank=int(rank),residual_energy_fraction=energy.tolist(),
        residual_shape_rank=int(np.sum(singular>1e-8*(singular[0] if len(singular) else 1))),
        proportional_residual_pairs=pairs,possible_residual_pairs=int(len(correlation)*(len(correlation)-1)//2),
        residual_singular_values=singular.tolist())

"""Group-size corrected readout, retaining every expert and its dispersion.

No gain fitting, label consumption, manager update or action access here.
The caller must supply a group decision validated for THIS public input.
"""
import numpy as np


def group_readout(experts,weights,ids,old_prediction,enabled=True):
    p=np.asarray(experts,dtype=float);w=np.asarray(weights,dtype=float);g=np.asarray(ids)
    if p.ndim!=1 or p.shape!=w.shape or p.shape!=g.shape or not len(p):raise ValueError('Readout dimensions differ')
    if not np.isfinite(p).all() or not np.isfinite(w).all() or not np.isfinite(old_prediction) or (w<0).any() or abs(w.sum()-1)>1e-12:raise ValueError('Invalid prediction or weight')
    if not np.issubdtype(g.dtype,np.integer):raise ValueError('Group IDs must be integer')
    apply=bool(enabled and np.all(g>=0));q=w.copy()
    if apply:
        size=np.array([np.sum(g==i) for i in g],dtype=float)
        if np.any(size>1):
            q=w/size;q/=q.sum()
            prediction=float(p[0]+q@(p-p[0]))
        else:prediction=float(old_prediction)  # exact singleton/disabled parity
    else:prediction=float(old_prediction)
    if not apply:g=np.arange(len(g))
    within=0.;between=0.
    for group in np.unique(g):
        mask=g==group;mass=float(q[mask].sum())
        if mass<=0:continue
        mean=float(p[mask][0]+q[mask]@(p[mask]-p[mask][0])/mass)
        within+=float(q[mask]@((p[mask]-mean)**2))
        between+=mass*(mean-prediction)**2
    total=float(q@((p-prediction)**2))
    if abs(total-within-between)>1e-10*max(1,total):raise ValueError('Variance decomposition differs')
    return dict(prediction=prediction,weights=q,applied=apply,within_variance=within,between_variance=between,total_variance=total)

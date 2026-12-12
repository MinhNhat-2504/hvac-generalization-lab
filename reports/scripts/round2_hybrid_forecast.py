"""Fixed public-regime forecast composition, with no target/reward inputs.

Background evolution and learned action response are separated. This is not a
controller or safety bound. Binary switching counterfactuals are out of scope.
"""
import numpy as np


def simple_mask(fan_state,occupied):
    state=np.asarray(fan_state)
    if state.ndim!=1 or not np.isin(state,(0,1,2,3)).all():raise ValueError('Invalid public fan state')
    return bool(occupied) & np.isin(state,(0,2))


def damped_path(temperature,trend,horizons,decay=.5):
    t=np.asarray(temperature,dtype=float);d=np.asarray(trend,dtype=float);h=np.asarray(horizons)
    if t.ndim!=1 or d.shape!=t.shape or h.ndim!=1 or not np.isfinite(t).all() or not np.isfinite(d).all():raise ValueError('Invalid background inputs')
    if not np.issubdtype(h.dtype,np.integer) or np.any(h<1) or not 0<decay<1:raise ValueError('Invalid horizon/decay')
    return t[None,:]+((1-decay**h)/(1-decay))[:,None]*d[None,:]


def one_step(public_predictions,fan_state,occupied):
    p=np.asarray(public_predictions,dtype=float)
    if p.ndim!=2 or p.shape[0]!=4 or not np.isfinite(p).all():raise ValueError('Expected four finite public predictor outputs')
    mask=simple_mask(fan_state,occupied)
    if mask.shape!=(p.shape[1],):raise ValueError('Region shape differs')
    return np.where(mask,p[1],p[3])


def trajectory(temperature,trend,dynamic_reference,dynamic_candidate,fan_state,occupied):
    ref=np.asarray(dynamic_reference,dtype=float);candidate=np.asarray(dynamic_candidate,dtype=float)
    if ref.ndim!=2 or ref.shape!=candidate.shape or not np.isfinite(ref).all() or not np.isfinite(candidate).all():raise ValueError('Invalid learned public forecast paths')
    mask=simple_mask(fan_state,occupied)
    background=damped_path(temperature,trend,np.arange(2,ref.shape[0]+2))
    if background.shape!=ref.shape or mask.shape!=(ref.shape[1],):raise ValueError('Forecast dimensions differ')
    # h=1 compensates sensor age; the stored physical targets correspond to h=2..7.
    background=np.where(mask[None,:],background,ref)
    return background+(candidate-ref)

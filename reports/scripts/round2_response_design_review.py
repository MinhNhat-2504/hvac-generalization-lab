"""Frozen-family expressivity and input-only support, not a response learner."""
import numpy as np
from round2_online_reheat import SHAPES

def heat_bank(raw,valve):
    raw=np.asarray(raw,float);valve=np.asarray(valve,float)
    if raw.ndim!=2 or raw.shape[1]!=5 or valve.shape!=(len(raw),) or not np.isfinite(raw).all() or not np.isfinite(valve).all() or np.any(raw[:,[0,4]]<0) or np.any((valve<0)|(valve>1)):
        raise ValueError('Finite public Nx5 and native valve fractions required')
    q=raw[:,0];supply=raw[:,2];gap=np.maximum(raw[:,3]-supply,0);hydraulic=valve*np.sqrt(raw[:,4])
    return np.column_stack([np.minimum(np.minimum(alpha*hydraulic*gap,q*gap),q*np.maximum(cap-supply,0))/10 for alpha,cap in SHAPES])

def thresholds(raw):
    raw=np.asarray(raw,float);q=raw[:,0];gap=np.maximum(raw[:,3]-raw[:,2],0);out=[]
    for alpha,cap in SHAPES:
        numerator=np.minimum(q*gap,q*np.maximum(cap-raw[:,2],0));denominator=alpha*np.sqrt(raw[:,4])*gap
        out.append(np.divide(numerator,denominator,out=np.full(len(raw),np.nan),where=denominator>0))
    return np.column_stack(out)

def input_support(past):
    """36 input differences; no future temperature or response labels in OLS."""
    a=np.asarray(past,float)
    if a.shape!=(37,11) or not np.isfinite(a).all():raise ValueError('Expected37causal public rows')
    heat=heat_bank(a[:,1:6],a[:,2]);dheat=np.diff(heat,axis=0)
    # All quantities known at each exposure; room temperature is aged input.
    nuisance=np.column_stack([np.diff(a[:,j]) for j in (1,3,4,5,6,7,8,9,10)])
    mean=nuisance.mean(0);scale=np.maximum(nuisance.std(0),1e-8)
    z=np.column_stack([np.ones(36),(nuisance-mean)/scale]);coef=np.linalg.lstsq(z,dheat,rcond=1e-10)[0];residual=dheat-z@coef
    energy=np.sum(dheat*dheat,axis=0);remaining=np.sum(residual*residual,axis=0)
    fractions=[None if e<=1e-20 else float(rr/e) for e,rr in zip(energy,remaining)]
    singular=np.linalg.svd(residual,compute_uv=False);rank=0 if singular[0]<1e-12 else int(sum(singular>max(singular[0]*1e-10,1e-12)))
    return dict(rows=36,nuisance_names=['bias','delta_qproxy','delta_supplyproxy','delta_watersensor','delta_pressurecommand','delta_receivedT','delta_headcount','delta_comfort','delta_pump','delta_fancommand'],
        nuisance_rank=int(np.linalg.matrix_rank(z,tol=1e-10)),projection_coefficients=coef.tolist(),raw_energy=energy.tolist(),residual_energy=remaining.tolist(),
        residual_energy_fraction=fractions,residual_singular_values=singular.tolist(),residual_rank=rank)

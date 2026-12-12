"""One development-selected structural hypothesis; no temperature gain/fit."""
import numpy as np
from round2_bounded_gate import probabilities

def predict(bundle,x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError('Finite Nx12 public inputs required')
    if np.any(x[:,[1,5]]<0) or np.any((x[:,[2,8]]<0)|(x[:,[2,8]]>1)):raise ValueError('Invalid public native inputs')
    q=x[:,1];gap=np.maximum(x[:,4]-x[:,3],0);limit=np.minimum(q*gap,q*np.maximum(308.15-x[:,3],0));factor=.1*np.sqrt(x[:,5])*gap
    ref=np.minimum(factor*x[:,2],limit)/10;candidate=np.minimum(factor*x[:,8],limit)/10;contrast=candidate-ref
    # Constant .1/308.15 and1e-12proxy cutoff locked BEFORE fresh generation.
    frozen=np.mean([probabilities(m['bounded'],x)[1] for m in bundle['members']],axis=0)
    return dict(primary=abs(contrast)>1e-12,zero=np.zeros(len(x),bool),linear=abs(factor*(x[:,8]-x[:,2])/10)>1e-12,frozen_nearest=frozen>=.5),contrast,frozen

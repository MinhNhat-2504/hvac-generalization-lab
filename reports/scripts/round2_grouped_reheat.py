"""Offline public-input valve contrasts; background forecasts remain immutable."""
import numpy as np
from scipy.optimize import nnls

KNOTS=(.05,.10,.25,.50,1.)

def design(x,knots):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError('Expected 12 finite public features')
    q=np.maximum(x[:,1],0)
    thermal=q*np.maximum(x[:,4]-x[:,3],0)/50.
    reference=np.clip(x[:,2],0,1);candidate=np.clip(x[:,8],0,1)
    return thermal[:,None]*np.stack([(np.minimum(candidate,k)-np.minimum(reference,k))/k for k in knots],axis=1)

def fit(x,y,knots,alpha=.001):
    z=design(x,knots);y=np.asarray(y,float)
    weights=[];scales=[]
    for horizon in (5,10,15,20,25,30):
        mask=x[:,9]==horizon
        a=z[mask];b=y[mask]
        scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-8)
        w,_=nnls(np.vstack([a/scale,np.sqrt(alpha)*np.eye(len(knots))]),np.r_[b,np.zeros(len(knots))])
        weights.append(w);scales.append(scale)
    return dict(knots=list(knots),weights=np.asarray(weights),scales=np.asarray(scales))

def predict(model,x):
    z=design(x,model['knots']);out=np.zeros(len(x))
    for j,h in enumerate((5,10,15,20,25,30)):
        mask=x[:,9]==h;out[mask]=(z[mask]/model['scales'][j])@model['weights'][j]
    return out

def add_increment(background,increment):
    """No base refit, clipping or arrival offset; exact identity for zero contrast."""
    background=np.asarray(background);increment=np.asarray(increment)
    if background.shape!=increment.shape:raise ValueError('Shape mismatch')
    result=background.copy();active=increment!=0
    result[active]=background[active]+increment[active]
    return result

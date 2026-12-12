"""Fixed bounded-history logistic ablation and distinct-state nonlinear vote."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from round2_response_gate import features
from round2_grouped_reheat import predict as amplitude

def transform(x,mean,scale):
    z=(features(x)-np.asarray(mean))/np.asarray(scale)
    z[:,9:11]=np.clip(z[:,9:11],-3.,3.)
    return z

def vote(z,labels,states,query):
    result=[]
    for state in sorted(set(states)):
        ix=np.flatnonzero(states==state);distance=np.mean((z[ix]-query)**2,axis=1);j=ix[np.argmin(distance)]
        result.append((float(np.min(distance)),str(state),int(j)))
    result.sort(key=lambda p:(p[0],p[1]));selected=result[:3]
    logw=-.5*np.array([p[0] for p in selected])/.5**2;w=np.exp(logw-logw.max())
    return float(w@labels[[p[2] for p in selected]]/w.sum())

def fit_model(x,y,ids,states,old_amplitude):
    unique=sorted(set(ids));first=np.array([np.flatnonzero(ids==i)[0] for i in unique]);active=np.array([max(abs(y[ids==i]))>1e-4 for i in unique])
    raw=features(x[first]);mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-8);z=transform(x[first],mean,scale)
    constant=float(active[0]) if len(set(active))==1 else None;design=np.column_stack([np.ones(len(z)),z]);weights=np.zeros(design.shape[1])
    if constant is None:
        count=np.bincount(active.astype(int),minlength=2);balanced=len(active)/(2*count[active.astype(int)])
        def objective(w):
            eta=design@w;g=design.T@(balanced*(expit(eta)-active))/len(active);g[1:]+=w[1:]
            return float(np.mean(balanced*(np.logaddexp(0,eta)-active*eta))+.5*sum(w[1:]**2)),g
        result=minimize(objective,weights,jac=True,method='L-BFGS-B',options=dict(maxiter=1000,gtol=1e-9,ftol=1e-12))
        if not result.success:raise ValueError(result.message)
        weights=result.x
    return dict(mean=mean,scale=scale,weights=weights,constant=constant,train_z=z,labels=active.astype(float),states=states[first],amplitude=old_amplitude,training_doses=len(unique),active_training_doses=int(active.sum()))

def probabilities(model,x):
    z=transform(x,model['mean'],model['scale']);logistic=np.full(len(x),model['constant']) if model['constant'] is not None else expit(np.column_stack([np.ones(len(x)),z])@np.asarray(model['weights']))
    neighbors=np.array([vote(np.asarray(model['train_z']),np.asarray(model['labels']),np.asarray(model['states']),q) for q in z])
    return logistic,neighbors

def predict_model(model,x):
    _,p=probabilities(model,x)
    if model['amplitude'] is None:a=np.zeros(len(x))
    else:
        amp={k:np.asarray(v) if k in ('weights','scales') else v for k,v in model['amplitude'].items()};a=amplitude(amp,x)
    return p,np.where(p>=.5,a,0.),a

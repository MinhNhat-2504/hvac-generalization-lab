"""Offline public-only response classifier followed by active-dose amplitude."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from round2_grouped_reheat import fit as fit_amplitude,predict as amplitude,KNOTS

def features(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError('Public features must be finite Nx12')
    ref=x[:,2];candidate=x[:,8];q=x[:,1];heat=np.maximum(x[:,4]-x[:,3],0)
    return np.column_stack([x[:,0],q,ref,x[:,3],x[:,4],x[:,5],x[:,6],x[:,7],candidate,x[:,10],x[:,11],candidate-ref,abs(candidate-ref),np.minimum(ref,candidate),np.maximum(ref,candidate),q*heat,q*ref,q*candidate])

def fit_classifier(x,label):
    z=features(x);label=np.asarray(label,float);mean=z.mean(0);scale=np.maximum(z.std(0),1e-8);z=(z-mean)/scale
    if len(set(label))==1:return dict(mean=mean,scale=scale,constant=float(label[0]),weights=np.zeros(z.shape[1]+1))
    design=np.column_stack([np.ones(len(z)),z]);counts=np.bincount(label.astype(int),minlength=2);weight=len(label)/(2*counts[label.astype(int)])
    def objective(w):
        eta=design@w;loss=np.mean(weight*(np.logaddexp(0,eta)-label*eta))+.5*np.sum(w[1:]**2)
        gradient=design.T@(weight*(expit(eta)-label))/len(label);gradient[1:]+=w[1:]
        return loss,gradient
    result=minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=1000,gtol=1e-9,ftol=1e-12))
    if not result.success:raise ValueError('Classifier fit failed: '+result.message)
    return dict(mean=mean,scale=scale,constant=None,weights=result.x)

def probability(model,x):
    z=(features(x)-np.asarray(model['mean']))/np.asarray(model['scale'])
    return np.full(len(x),model['constant']) if model['constant'] is not None else expit(np.column_stack([np.ones(len(x)),z])@np.asarray(model['weights']))

def fit_model(x,y,ids):
    ids=np.asarray(ids);unique=sorted(set(ids));first=np.array([np.flatnonzero(ids==i)[0] for i in unique]);active=np.array([np.max(abs(y[ids==i]))>1e-4 for i in unique])
    classifier=fit_classifier(x[first],active)
    row_active=np.isin(ids,np.array(unique)[active])
    if not np.any(row_active):amp=None
    else:amp=fit_amplitude(x[row_active],y[row_active],KNOTS,.001)
    return dict(classifier=classifier,amplitude=amp,training_doses=len(unique),active_training_doses=int(active.sum()))

def predict_model(model,x):
    p=probability(model['classifier'],x)
    if model['amplitude'] is None:a=np.zeros(len(x))
    else:
        m={k:np.asarray(v) if k in ('weights','scales') else v for k,v in model['amplitude'].items()};a=amplitude(m,x)
    return p,np.where(p>=.5,a,0.),a

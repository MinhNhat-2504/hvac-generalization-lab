"""Public-only response templates and fixed monotone temporal priors.

Offline counterfactual supervision; no building identifier at inference.
"""
import numpy as np
from scipy.optimize import nnls
from round2_response_gate import features as history_features
from round2_grouped_reheat import design,KNOTS

HORIZONS=np.array([5.,10.,15.,20.,25.,30.])
TAUS=np.array([5.,15.,45.])

def physical_features(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError('Finite Nx12 public input required')
    ref=x[:,2];v=x[:,8];q=x[:,1];gap=np.maximum(x[:,4]-x[:,3],0.)
    return np.column_stack([q,ref,x[:,3],x[:,4],x[:,5],v,v-ref,abs(v-ref),np.minimum(v,ref),np.maximum(v,ref),q*gap,q*ref,q*v])

def drive(x):
    x=np.asarray(x,float)
    return np.maximum(x[:,1],0.)*np.maximum(x[:,4]-x[:,3],0.)/50.*(x[:,8]-x[:,2])

def isotonic(values):
    """Equal-weight PAVA, followed by the nonnegative constraint."""
    values=np.asarray(values,float)
    if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Finite curve required')
    blocks=[]
    for value in values:
        blocks.append([float(value),1])
        while len(blocks)>1 and blocks[-2][0]>blocks[-1][0]:
            right=blocks.pop();left=blocks.pop();n=left[1]+right[1]
            blocks.append([(left[0]*left[1]+right[0]*right[1])/n,n])
    return np.maximum(np.concatenate([np.full(n,v) for v,n in blocks]),0.)

def nearest(z,states,query):
    choices=[]
    for state in sorted(set(states)):
        ix=np.flatnonzero(states==state);dist=np.mean((z[ix]-query)**2,axis=1);j=int(ix[np.argmin(dist)])
        choices.append((float(np.min(dist)),str(state),j))
    choices.sort(key=lambda p:(p[0],p[1]));selected=choices[:3]
    logw=-np.array([v[0] for v in selected])/(2*.5**2);w=np.exp(logw-max(logw));w/=sum(w)
    return np.array([v[2] for v in selected]),w

def normalize(raw,mean,scale,history=False):
    z=(raw-np.asarray(mean))/np.asarray(scale)
    if history:z[:,9:11]=np.clip(z[:,9:11],-3.,3.)
    return z

def _fit_nnls(z,y,w):
    scale=np.maximum(np.sqrt(np.sum(w[:,None]*z*z,axis=0)/sum(w)),1e-8)
    a=z/scale*np.sqrt(w[:,None]);b=y*np.sqrt(w)
    coef,_=nnls(np.vstack([a,np.sqrt(.001)*np.eye(z.shape[1])]),np.r_[b,np.zeros(z.shape[1])])
    return dict(scale=scale,weights=coef)

def monotone_design(x):
    basis=design(x,KNOTS)
    time=1.-np.exp(-np.asarray(x)[:,9,None]/TAUS[None,:])
    return (basis[:,:,None]*time[:,None,:]).reshape(len(x),-1)

def fit(x,y,ids,states,buildings):
    x=np.asarray(x,float);y=np.asarray(y,float);ids=np.asarray(ids);states=np.asarray(states);buildings=np.asarray(buildings)
    keys=sorted(set(ids));ixs=[]
    for key in keys:
        ix=np.flatnonzero(ids==key);ix=ix[np.argsort(x[ix,9])]
        np.testing.assert_array_equal(x[ix,9],HORIZONS)
        np.testing.assert_allclose(np.delete(x[ix],9,axis=1),np.repeat(np.delete(x[ix[:1]],9,axis=1),6,axis=0),atol=1e-12,rtol=0)
        ixs.append(ix)
    first=np.array([ix[0] for ix in ixs]);labels=np.array([max(abs(y[ix]))>1e-4 for ix in ixs]);state_ids=states[first]
    raw=physical_features(x[first]);mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-8);z=normalize(raw,mean,scale)
    h=history_features(x[first]);hm=h.mean(0);hs=np.maximum(h.std(0),1e-8);hz=normalize(h,hm,hs,True)
    active_dose=np.flatnonzero(labels);active_rows=np.isin(ids,np.array(keys)[labels]);row_weight=np.zeros(len(x))
    for b in sorted(set(buildings[active_rows])):
        bst=sorted(set(states[active_rows&(buildings==b)]))
        for s in bst:
            six=active_rows&(buildings==b)&(states==s);row_weight[six]=1/(len(bst)*sum(six))
    if np.any(active_rows):row_weight[active_rows]*=sum(active_rows)/sum(row_weight)
    flexible=[]
    for horizon in HORIZONS:
        mask=active_rows&(x[:,9]==horizon)
        flexible.append(_fit_nnls(design(x[mask],KNOTS),y[mask],row_weight[mask]) if mask.any() else None)
    monotone=_fit_nnls(monotone_design(x[active_rows]),y[active_rows],row_weight[active_rows]) if active_rows.any() else None
    curves=[]
    for j in active_dose:
        ix=ixs[j];d=drive(x[ix]);assert np.min(abs(d))>1e-12
        curves.append(isotonic(y[ix]/d))
    return dict(mean=mean,scale=scale,z=z,history_mean=hm,history_scale=hs,history_z=hz,labels=labels.astype(float),states=state_ids,
        active_indices=active_dose,active_curves=np.array(curves).reshape(-1,6),flexible=flexible,monotone=monotone,
        training_doses=len(keys),active_training_doses=int(sum(labels)))

def _linear(m,z):
    return np.zeros(len(z)) if m is None else (z/np.array(m['scale']))@np.array(m['weights'])

def predict(model,x):
    x=np.asarray(x,float);raw=physical_features(x);z=normalize(raw,model['mean'],model['scale']);hz=normalize(history_features(x),model['history_mean'],model['history_scale'],True)
    states=np.asarray(model['states']);labels=np.asarray(model['labels']);old=[];new=[];template=np.zeros(len(x));curve=np.array(model['active_curves']);active=np.array(model['active_indices'],int)
    for i,(query,hquery) in enumerate(zip(z,hz)):
        ix,w=nearest(np.array(model['z']),states,query);new.append(float(w@labels[ix]))
        ix,w=nearest(np.array(model['history_z']),states,hquery);old.append(float(w@labels[ix]))
        if len(active):
            ix,w=nearest(np.array(model['z'])[active],states[active],query)
            horizon=np.flatnonzero(HORIZONS==x[i,9])
            if len(horizon)!=1:raise ValueError('Unsupported response horizon')
            template[i]=drive(x[i:i+1])[0]*float(w@curve[ix,horizon[0]])
    old=np.array(old);new=np.array(new);flex=np.zeros(len(x))
    for j,h in enumerate(HORIZONS):
        mask=x[:,9]==h;flex[mask]=_linear(model['flexible'][j],design(x[mask],KNOTS))
    mono=_linear(model['monotone'],monotone_design(x))
    pred=dict(zero=np.zeros(len(x)),matched_baseline=np.where(old>=.5,flex,0.),
        shape_only=np.where(old>=.5,mono,0.),gate_only=np.where(new>=.5,flex,0.),
        joint_global=np.where(new>=.5,mono,0.),primary=np.where(new>=.5,template,0.))
    return dict(old_gate=old,new_gate=new),pred,dict(flexible=flex,global_monotone=mono,conditional_template=template)

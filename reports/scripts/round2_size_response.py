"""Fixed size-aware reheat experiment; public geometry, no identity at inference."""
import numpy as np
from round2_reheat_shape import physical_features, nearest, _fit_nnls, HORIZONS
from round2_grouped_reheat import design, KNOTS

def checked(x, area):
    x=np.asarray(x,float);area=np.asarray(area,float)
    if x.ndim!=2 or x.shape[1]!=12 or area.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(area).all() or np.any(area<=0):
        raise ValueError('Finite Nx12 public inputs and positive per-row area required')
    if np.any(x[:,1]<0):raise ValueError('Negative flow proxy')
    return x,area

def features(x,area):
    x,area=checked(x,area)
    # Fixed 100 m2 reference makes dimensions legible; no fitted area exponent.
    return np.column_stack([physical_features(x),np.log(area/100.),np.log1p(100.*x[:,1]/area)])

def basis(x,area,size):
    x,area=checked(x,area);b=design(x,KNOTS)
    # Learn nonnegative ordinary-drive AND size-density contributions. Neither
    # component is forced to explain all response; six horizons remain separate.
    return np.column_stack([b,b*100./area[:,None]]) if size else b

def fit(x,y,area,ids,states,buildings):
    x,area=checked(x,area);y=np.asarray(y,float)
    ids=np.asarray(ids);states=np.asarray(states);buildings=np.asarray(buildings)
    if y.shape!=(len(x),) or not np.isfinite(y).all():raise ValueError('Finite target required')
    indices=[]
    for key in sorted(set(ids)):
        ix=np.flatnonzero(ids==key);ix=ix[np.argsort(x[ix,9])]
        np.testing.assert_array_equal(x[ix,9],HORIZONS)
        assert np.ptp(area[ix])==0
        np.testing.assert_allclose(np.delete(x[ix],9,axis=1),np.repeat(np.delete(x[ix[:1]],9,axis=1),6,axis=0),rtol=0,atol=1e-12)
        indices.append(ix)
    first=np.array([ix[0] for ix in indices]);labels=np.array([np.max(abs(y[ix]))>1e-4 for ix in indices])
    gate={}
    for name,raw in (('physical',physical_features(x[first])),('size',features(x[first],area[first]))):
        mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-8)
        gate[name]=dict(mean=mean,scale=scale,z=(raw-mean)/scale)
    active=np.isin(ids,np.array(sorted(set(ids)))[labels]);weight=np.zeros(len(x))
    for b in sorted(set(buildings[active])):
        ss=set(states[active&(buildings==b)])
        for s in ss:
            m=active&(buildings==b)&(states==s);weight[m]=1/(len(ss)*sum(m))
    if active.any():weight*=sum(active)/sum(weight)
    amplitudes={}
    for name,size in (('ordinary',False),('size',True)):
        z=basis(x,area,size);models=[]
        for h in HORIZONS:
            m=active&(x[:,9]==h)
            models.append(_fit_nnls(z[m],y[m],weight[m]) if m.any() else None)
        amplitudes[name]=models
    return dict(gate=gate,labels=labels,states=states[first],amplitudes=amplitudes)

def predict(model,x,area):
    x,area=checked(x,area);scores={};amps={}
    for name,raw in (('physical',physical_features(x)),('size',features(x,area))):
        m=model['gate'][name];q=(raw-np.array(m['mean']))/np.array(m['scale']);values=[]
        for row in q:
            ix,w=nearest(np.array(m['z']),np.array(model['states']),row)
            values.append(float(w@np.array(model['labels'])[ix]))
        scores[name]=np.array(values)
    if not np.isin(x[:,9],HORIZONS).all():raise ValueError('Unsupported horizon')
    for name,size in (('ordinary',False),('size',True)):
        z=basis(x,area,size);values=np.zeros(len(x))
        for j,h in enumerate(HORIZONS):
            m=x[:,9]==h;am=model['amplitudes'][name][j]
            if am is not None:values[m]=(z[m]/np.array(am['scale']))@np.array(am['weights'])
        amps[name]=values
    pred={'zero':np.zeros(len(x))}
    for name,gate,amp in (('matched','physical','ordinary'),('gate_only','size','ordinary'),('amplitude_only','physical','size'),('primary','size','size')):
        pred[name]=np.where(scores[gate]>=.5,amps[amp],0.)
    return scores,amps,pred

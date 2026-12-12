"""Read-only origin baseline arithmetic; no model fit or controller changes."""
import numpy as np
from round2_direct_forcing import INPUT_COLUMNS


def trace(extractor,current,past,t,commands,gain,forcing):
    t=np.array(t,dtype=float,copy=True);origin=t.copy();states=[];inputs=[];terms=[]
    if len(commands)!=7:raise ValueError('Seven realised commands required')
    for i,action in enumerate(commands):
        x=extractor.features(t,np.zeros_like(t),t,t,past if i==0 else current,action)
        u=x[:,INPUT_COLUMNS];dose=gain*u;t=t+forcing+dose.sum(axis=1)
        if not np.isfinite(t).all():raise ValueError('Nonfinite baseline')
        states.append(t.copy());inputs.append(u.copy());terms.append(dose.copy())
    states=np.array(states);terms=np.array(terms)
    if not np.allclose(states[-1]-origin,7*forcing+terms.sum(axis=(0,2)),rtol=0,atol=3e-12):raise ValueError('Baseline increment does not close')
    return dict(path=states,inputs=np.array(inputs),terms=terms)


def reanchor(delta,gain,previous_u):
    return np.asarray(delta)-np.einsum('ni,ni->n',gain,previous_u)


def residual_drift(first,later):
    """Signed identity for y_later-y_first; components not causal MAE shares."""
    a,b=first,later
    parts=dict(target=np.asarray(b['target'])-a['target'],
        initial=-(np.asarray(b['temperature'])-a['temperature']),
        forcing=-7*(np.asarray(b['forcing'])-a['forcing']))
    da=np.asarray(a['trace']['terms']).sum(axis=0);db=np.asarray(b['trace']['terms']).sum(axis=0)
    for j,name in enumerate(('air','reheat','outside','occupancy')):parts[name]=-(db-da)[:,j]
    residual=(np.asarray(b['target'])-np.asarray(b['trace']['path'])[-1])-(np.asarray(a['target'])-np.asarray(a['trace']['path'])[-1])
    if not np.allclose(sum(parts.values()),residual,rtol=0,atol=3e-12):raise ValueError('Residual drift does not close')
    return dict(residual=residual,parts=parts)

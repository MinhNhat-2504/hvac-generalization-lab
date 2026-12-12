"""Public-command proxy envelopes; empirical model uncertainty, not a CI."""
import numpy as np

CENTER=.1
DOMAIN=(.003,3.)  # Existing hypothesis-bank support; no new scale grid.
EPS=1e-12
CAP=308.15
MAX_RADIUS=max(abs(np.log(v/CENTER)) for v in DOMAIN)

def validate(x):
    x=np.asarray(x,float)
    if x.shape!=(12,) or not np.isfinite(x).all():raise ValueError('Finite12 public features required')
    if x[1]<0 or x[5]<0 or min(x[2],x[8])<0 or max(x[2],x[8])>1:raise ValueError('Invalid flow/pressure/valves')
    return x

def interval(radius):
    if not np.isfinite(radius) or radius<0:raise ValueError('Invalid radius')
    return max(DOMAIN[0],CENTER*np.exp(-radius)),min(DOMAIN[1],CENTER*np.exp(radius))

def envelope(x,radius):
    x=validate(x);lo,hi=interval(radius)
    q,vr,S,W,P=x[1:6];vc=x[8];k=np.sqrt(P)*max(W-S,0)
    limit=min(q*max(W-S,0),q*max(CAP-S,0))
    points=[lo,hi]
    for v in (vr,vc):
        if k*v>0:
            t=limit/(k*v)
            if lo<t<hi:points.append(t)
    def effect(a):return (min(a*k*vc,limit)-min(a*k*vr,limit))/10
    contrasts=[effect(a) for a in points];mn,mx=min(contrasts),max(contrasts)
    absolute_min=0. if mn<=0<=mx else min(abs(mn),abs(mx));absolute_max=max(abs(mn),abs(mx))
    # -1 is explicit abstention; never silently mapped to 'flat'.
    decision=1 if absolute_min>EPS else 0 if absolute_max<=EPS else -1
    headroom=[(limit-min(a*k*vr,limit))/10 for a in (lo,hi)]
    return dict(alpha_interval=[float(lo),float(hi)],remaining_proxy_interval=[float(min(headroom)),float(max(headroom))],
                contrast_interval=[float(mn),float(mx)],possible_flat=bool(absolute_min<=EPS),possible_active=bool(absolute_max>EPS),decision=decision)

def score(x,label):
    def includes(r):return envelope(x,r)['possible_active' if label else 'possible_flat']
    if includes(0.):return 0.
    if not includes(MAX_RADIUS):return None
    lo,hi=0.,MAX_RADIUS
    for _ in range(60):
        mid=(lo+hi)/2
        if includes(mid):hi=mid
        else:lo=mid
    return float(hi)

def calibrate(x,y,buildings):
    scores=[score(v,bool(t)) for v,t in zip(x,y)]
    grouped={str(b):max([s for s,g in zip(scores,buildings) if g==b and s is not None],default=0.) for b in sorted(set(buildings))}
    radius=max(grouped.values(),default=0.)
    # Outward numerical padding only, not an outcome-selected safety margin.
    if radius:radius=min(MAX_RADIUS,radius+1e-10)
    return dict(radius=radius,alpha_interval=list(interval(radius)),building_max_scores=grouped,unsupported=sum(s is None for s in scores),
                method='Single building-max empirical compatibility envelope; no probability or distribution-free coverage guarantee.',proxy_units='Arbitrary public heatproxy units, NOTW orKelvin')

def metrics(y,outputs):
    y=np.asarray(y,bool);d=np.array([o['decision'] for o in outputs]);covered=np.array([o['possible_active' if t else 'possible_flat'] for o,t in zip(outputs,y)])
    n=len(y);dec=d>=0
    return dict(doses=n,active=int(y.sum()),flat=int((~y).sum()),abstentions=int((~dec).sum()),
                label_set_coverage=None if not n else float(covered.mean()),decisive_coverage=None if not n else float(dec.mean()),
                selective_accuracy=None if not dec.any() else float((d[dec]==y[dec]).mean()),
                active_decisive_recall=None if not y.any() else float(np.mean(d[y]==1)),flat_decisive_recall=None if y.all() else float(np.mean(d[~y]==0)),
                false_active=int(sum((d==1)&~y)),false_flat=int(sum((d==0)&y)))

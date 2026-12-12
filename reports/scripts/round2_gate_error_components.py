"""Post-hoc accounting identities, not a fitted model or deployed oracle."""
import numpy as np

CELLS=('tp','fn','fp','tn')

def classify(y,score,ids):
    y=np.asarray(y,float);score=np.asarray(score,float);ids=np.asarray(ids)
    if y.shape!=score.shape or y.shape!=ids.shape or not np.isfinite(y).all() or not np.isfinite(score).all():
        raise ValueError('Expected aligned finite row arrays')
    active=np.zeros(len(y),bool);positive=score>=.5;cells=np.empty(len(y),dtype='<U2')
    for key in sorted(set(ids)):
        m=ids==key
        if np.ptp(score[m])>1e-12:raise ValueError('One score required per delivered dose')
        a=bool(np.max(abs(y[m]))>1e-4);p=bool(positive[m][0]);active[m]=a
        cells[m]='tp' if a and p else 'fn' if a else 'fp' if p else 'tn'
    return active,positive,cells

def row_weights(buildings,states=None):
    buildings=np.asarray(buildings);out=np.zeros(len(buildings));unique=sorted(set(buildings))
    if not unique:raise ValueError('Empty group')
    for b in unique:
        m=buildings==b
        if states is None:out[m]=1/(len(unique)*m.sum())
        else:
            states=np.asarray(states);keys=sorted(set(states[m]))
            for s in keys:
                ix=m&(states==s);out[ix]=1/(len(unique)*len(keys)*ix.sum())
    np.testing.assert_allclose(out.sum(),1.,atol=1e-12,rtol=0)
    return out

def account(y,amplitude,score,ids,buildings,states=None):
    y=np.asarray(y,float);amplitude=np.asarray(amplitude,float)
    if amplitude.shape!=y.shape or not np.isfinite(amplitude).all():raise ValueError('Invalid amplitude')
    active,positive,cells=classify(y,score,ids);weight=row_weights(buildings,states)
    primary=np.where(positive,amplitude,0.)
    variants=dict(zero=np.zeros(len(y)),primary=primary,ungated=amplitude,
        oracle_gate=np.where(active,amplitude,0.),
        oracle_amplitude=np.where(positive,y,0.))
    errors={n:abs(p-y) for n,p in variants.items()}
    contributions={c:{n:float(np.dot(weight*(cells==c),e)) for n,e in errors.items()} for c in CELLS}
    totals={n:float(weight@e) for n,e in errors.items()}
    for n,total in totals.items():assert abs(total-sum(contributions[c][n] for c in CELLS))<1e-12
    for c in ('fn','tn'):
        assert abs(contributions[c]['primary']-contributions[c]['zero'])<1e-12
    return dict(totals_K=totals,contributions_K=contributions,
        delta_primary_minus_zero_K={c:contributions[c]['primary']-contributions[c]['zero'] for c in CELLS},
        dose_counts={c:len(set(np.asarray(ids)[cells==c])) for c in CELLS},
        row_counts={c:int(sum(cells==c)) for c in CELLS},
        primary_error_share={c:contributions[c]['primary']/totals['primary'] if totals['primary'] else None for c in CELLS})

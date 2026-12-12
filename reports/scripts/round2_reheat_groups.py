"""Past-input-only conditional shape grouping; not a thermal/control learner."""
import numpy as np


def complete_link_groups(compatible,supported):
    """Deterministic ascending complete-link partition; no transitive shortcut."""
    groups=[]
    for j in range(len(supported)):
        if not supported[j]:continue
        for g in groups:
            if all(compatible[j,i] for i in g):g.append(j);break
        else:groups.append([j])
    return groups


def fit_groups(heat,nuisance,origins,label_indices,cut):
    h=np.asarray(heat,dtype=float);x=np.asarray(nuisance,dtype=float)
    origins=np.asarray(origins);labels=np.asarray(label_indices)
    if h.ndim!=2 or x.ndim!=2 or len(h)!=len(x) or len(origins)!=len(h) or len(labels)!=len(h):raise ValueError('Invalid grouping design')
    past=(origins<cut)&(labels>0)&(labels<=cut)
    h=h[past];x=x[past]
    if not np.isfinite(h).all() or not np.isfinite(x).all():raise ValueError('Nonfinite historical input')
    result=dict(cut=int(cut),past_rows=len(h),latest_fit_origin=int(origins[past].max()) if past.any() else None,
        latest_available_label=int(labels[past].max()) if past.any() else None)
    if len(h)<max(48,2*(x.shape[1]+1)):return dict(result,status='insufficient_history')
    mean=x.mean(axis=0);std=x.std(axis=0);keep=std>1e-12
    z=np.column_stack([np.ones(len(x)),(x[:,keep]-mean[keep])/std[keep]])
    beta,_,rank,_=np.linalg.lstsq(z,h,rcond=1e-10)
    residual=h-z@beta;norm=np.linalg.norm(residual,axis=0)
    variation=np.linalg.norm(h-h.mean(axis=0),axis=0)
    supported=(variation>1e-10)&(norm>1e-8*variation)
    normalized=np.divide(residual,norm,out=np.zeros_like(residual),where=norm>0)
    cosine=normalized.T@normalized
    compatible=(cosine>1-1e-8)&supported[:,None]&supported[None,:]
    groups=complete_link_groups(compatible,supported);pairs=[];between=[]
    group_of={j:k for k,g in enumerate(groups) for j in g};valid=np.flatnonzero(supported)
    for pos,i in enumerate(valid):
        for j in valid[pos+1:]:
            slope=max(0.,float(residual[:,i]@residual[:,j]/(residual[:,i]@residual[:,i])))
            coeff=beta[:,j]-slope*beta[:,i]
            pair=dict(left=int(i),right=int(j),positive_scale=slope,nuisance_coefficients=coeff.tolist(),
                training_residual_rms=float(norm[j]/np.sqrt(len(h))),
                past_relative_rmse=float(np.linalg.norm(residual[:,j]-slope*residual[:,i])/norm[j]))
            (pairs if group_of[i]==group_of[j] else between).append(pair)
    return dict(result,status='past_input_groups',supported_shapes=int(supported.sum()),unsupported_shapes=np.flatnonzero(~supported).tolist(),
        groups=groups,pairs=pairs,between_pairs=between,nuisance_rank=int(rank),nuisance_mean=mean.tolist(),nuisance_std=std.tolist(),nuisance_keep=keep.tolist())


def test_groups(fit,heat,nuisance,origins,label_indices,end):
    if fit['status']!='past_input_groups':return dict(status='no_frozen_groups',future_rows=0,pairs=[])
    h=np.asarray(heat,dtype=float);x=np.asarray(nuisance,dtype=float);origins=np.asarray(origins);labels=np.asarray(label_indices)
    # Labels are used only as an availability guard; no label temperature or
    # error enters either fitting or future input-contrast evaluation.
    mask=(origins>=fit['cut'])&(origins<end)&(labels>0)&(labels<=end)
    h=h[mask];x=x[mask]
    if not np.isfinite(h).all() or not np.isfinite(x).all():raise ValueError('Nonfinite evaluation input')
    if not len(h):return dict(status='no_future_support',future_rows=0,pairs=[])
    keep=np.array(fit['nuisance_keep']);mean=np.array(fit['nuisance_mean']);std=np.array(fit['nuisance_std'])
    z=np.column_stack([np.ones(len(x)),(x[:,keep]-mean[keep])/std[keep]])
    outputs={}
    for name in ('pairs','between_pairs'):
        rows=[]
        for pair in fit[name]:
            contrast=h[:,pair['right']]-pair['positive_scale']*h[:,pair['left']]-z@np.asarray(pair['nuisance_coefficients'])
            relative=float(np.sqrt(np.mean(contrast**2))/pair['training_residual_rms'])
            rows.append(dict(left=pair['left'],right=pair['right'],future_relative_rmse=relative,
                exceeds_1percent=relative>.01,exceeds_10percent=relative>.1))
        outputs[name]=rows
    return dict(status='frozen_group_future_input_check',future_rows=len(h),**outputs,
        future_end=int(end),latest_future_origin=int(origins[mask].max()))

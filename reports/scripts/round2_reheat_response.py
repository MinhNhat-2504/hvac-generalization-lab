"""Single-valve diagnostic actions; no controller or fitted coefficients."""
import numpy as np

BRANCHES=('reference','sham','down_10pp','up_10pp','closed')


def valve_branch(reference,index,kind):
    if kind not in BRANCHES:raise ValueError('Unknown reheat branch')
    action={k:np.array(v,copy=True) for k,v in reference.items()}
    fraction=(float(action['continuous_action'][index])+1)/2
    target=fraction if kind in ('reference','sham') else (0. if kind=='closed' else np.clip(fraction+(.1 if kind=='up_10pp' else -.1),0,1))
    if kind not in ('reference','sham'):action['continuous_action'][index]=2*target-1
    for k in action:
        mask=np.ones(action[k].shape,dtype=bool)
        if k=='continuous_action':mask[index]=False
        if not np.array_equal(action[k][mask],reference[k][mask]):raise ValueError('Non-valve command changed')
    return action,float((float(action['continuous_action'][index])+1)/2-fraction)


def effect_metrics(prediction,actual,reference_prediction,reference_actual,region):
    pred=np.asarray(prediction)-reference_prediction;truth=np.asarray(actual)-reference_actual
    if pred.shape!=truth.shape or pred.ndim!=2 or not np.isfinite(pred).all() or not np.isfinite(truth).all():raise ValueError('Invalid effect paths')
    e=pred-truth
    return dict(target_predicted_K=pred[:,region].tolist(),target_actual_K=truth[:,region].tolist(),
        target_error_K=e[:,region].tolist(),all_region_mae_K=np.mean(abs(e),axis=1).tolist(),
        nontarget_actual_max_K=np.max(abs(np.delete(truth,region,axis=1)),axis=1).tolist())

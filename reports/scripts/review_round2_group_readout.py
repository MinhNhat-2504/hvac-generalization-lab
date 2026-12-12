"""Score fixed shadow readouts only after predictions/weights are recorded."""
import json
import numpy as np
from analyze_round2_group_readout import REPO,OUT,PARENT,BASE,sha,write


def metric(e):
    e=np.asarray(e)
    return dict(n=int(e.size),mae=float(np.mean(abs(e))) if e.size else None,bias=float(e.mean()) if e.size else None,
        max_abs_K=float(np.max(abs(e))) if e.size else None)


def main():
    plan=json.loads((OUT/'protocol.json').read_text());run=json.loads((OUT/'run_review.json').read_text())
    for n,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Frozen readout source differs')
    for path,digest in plan['input_sha256'].items():
        if sha(REPO/path)!=digest:raise ValueError('Readout input differs')
    if run['protocol_sha256']!=sha(OUT/'protocol.json') or run['arrays_sha256']!=sha(OUT/'shadow_readout.npz'):raise ValueError('Readout record differs')
    with np.load(OUT/'shadow_readout.npz',allow_pickle=False) as a:d={k:a[k] for k in a.files}
    with np.load(PARENT,allow_pickle=False) as a:p={k:a[k] for k in ('index','targets','predictions','occupied','heating','ready')}
    ix=d['index'];pred=d['predictions'];apply=d['applied'];q=d['dynamic_weights'];n=p['targets'].shape[1]
    if not np.array_equal(ix,p['index']) or pred.shape!=(len(ix),3,n) or not np.isfinite(pred).all() or not np.isfinite(q).all():raise ValueError('Finite coverage differs')
    if not np.array_equal(pred[:,0],p['predictions'][:,4]) or not np.array_equal(pred[:,2][~apply],pred[:,0][~apply]):raise ValueError('Old/inactive prediction parity differs')
    if np.any(q<0) or np.max(abs(q.sum(axis=2)-1))>1e-12:raise ValueError('Invalid readout weights')
    if np.max(abs(d['within_variance']+d['between_variance']-d['total_variance']))>1e-10:raise ValueError('Lost within-group variance')
    names=['persistence','trend','aligned_anchor','linear_reheat','old_weights','static_group_balanced','dynamic_group_balanced']
    allpred=np.concatenate([p['predictions'][:,:4],pred],axis=1);errors=allpred-p['targets'][:,None,:]
    masks=dict(overall=ix>=288,occupied=(ix>=288)&p['occupied'],occupied_reheat=((ix>=288)&p['occupied'])[:,None]&p['heating'],
        active=apply,arrival=(ix>=864)&(ix<=871),temporal_extension=ix>=882)
    scores={label:{name:metric(errors[:,j][mask].reshape(-1)) for j,name in enumerate(names)} for label,mask in masks.items()}
    regions=[]
    for z in range(n):
        mask=apply[:,z]
        if mask.sum()>=24:regions.append(dict(region=z,active_points=int(mask.sum()),old_mae_K=metric(errors[:,4,z][mask])['mae'],
            new_mae_K=metric(errors[:,6,z][mask])['mae']))
    old='old_weights';new='dynamic_group_balanced'
    gates=dict(active_gain=scores['active'][new]['mae'] is not None and scores['active'][new]['mae']<=.95*scores['active'][old]['mae'],
        occupied_reheat_gain=scores['occupied_reheat'][new]['mae']<=.95*min(scores['occupied_reheat'][name]['mae'] for name in names[:-1]),
        aggregate_guard=all(scores[label][new]['mae']<=1.01*scores[label][old]['mae'] for label in ('overall','occupied')),
        arrival_guard=scores['arrival'][new]['mae']<=scores['arrival'][old]['mae'],
        per_region_guard=bool(regions) and all(r['new_mae_K']<=1.05*r['old_mae_K'] for r in regions))
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),
        run_review_sha256=sha(OUT/'run_review.json'),arrays_sha256=sha(OUT/'shadow_readout.npz'),scores=scores,regions=regions,gates=gates,
        one_case_readout_screen_pass=all(gates.values()),
        application_region_steps=int(apply.sum()),actual_changed_predictions=int(np.sum(abs(pred[:,2]-pred[:,0])>1e-12)),
        within_variance_preserved_region_steps=int(np.sum(apply&(d['within_variance']>1e-20))),
        mean_within_std_K=float(np.mean(np.sqrt(np.maximum(0,d['within_variance'][apply])))),
        mean_total_std_K=float(np.mean(np.sqrt(np.maximum(0,d['total_variance'][apply])))),
        checks=dict(full_finite_coverage=True,inactive_and_disabled_parity_exact=True,weights_valid=True,variance_identity_checked=True),
        scope='One exposed Denver7 current-state reconstruction shadow. No 30-minute path/counterfactual/comfort/control/independent validation or V13 qualification. Forecasts/gains/groups/oldlosses unchanged; only readout weights differ, targets scored after recording.')
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(scores=scores,gates=gates,applied=result['application_region_steps'],changed=result['actual_changed_predictions']),indent=2))


if __name__=='__main__':main()

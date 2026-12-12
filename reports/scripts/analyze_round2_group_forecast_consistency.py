"""Posthoc readout-consistency audit; forecasts never feed manager decisions."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write


def main():
    base=REPO/'experiments/round2/analysis';out=base/'reheat_group_manager'
    review=out/'verified_review.json';d=json.loads(review.read_text());trace=base/'reheat_input_trace/public_trace.npz'
    if d['status']!='complete_verified' or sha(out/'manager_trace.npz')!=d['arrays_sha256']:raise ValueError('Unverified groups')
    with np.load(trace,allow_pickle=False) as a:ix=a['index'];pred=a['expert_temperature'][:,:,1:]
    with np.load(out/'manager_trace.npz',allow_pickle=False) as a:
        if not np.array_equal(a['index'],ix[1:]):raise ValueError('Forecast input timing differs')
        active=a['active'];groups=a['dynamic_groups']
    ranges=[];maximum=None
    for k,z in zip(*np.nonzero(active)):
        ids=groups[k,z]
        for group in set(ids[ids>=0]):
            members=np.flatnonzero(ids==group)
            if len(members)<2:continue
            spread=float(np.ptp(pred[k+1,z,members]));ranges.append(spread)
            if maximum is None or spread>maximum['range_K']:maximum=dict(index=int(ix[k+1]),region=int(z),members=members.tolist(),range_K=spread)
    values=np.asarray(ranges)
    result=dict(status='complete_verified',source_sha256=sha(__file__),manager_review_sha256=sha(review),trace_sha256=sha(trace),
        multi_expert_group_uses=len(ranges),mean_range_K=float(values.mean()),median_range_K=float(np.median(values)),p90_range_K=float(np.quantile(values,.9)),
        range_above_001K=int(np.sum(values>.01)),range_above_005K=int(np.sum(values>.05)),maximum=maximum,
        scope='Posthoc model-forecast dispersion only, no physical temperature labels or forecast errors used. Groups fixed before reading forecasts; no grouping/rule/weight change or efficacy claim. Input-equivalent shapes need not have identical independently learned temperature gains.')
    write(out/'forecast_consistency.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()

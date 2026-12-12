"""Posthoc oracle lower bound for convex mixing; never a deployed forecast."""
import json
import numpy as np
from analyze_round2_group_readout import REPO,BASE,OUT,PARENT,sha,write


def convex_error_bound(experts,target):
    p=np.asarray(experts,dtype=float);y=np.asarray(target,dtype=float)
    if p.ndim!=2 or y.shape!=(len(p),) or not np.isfinite(p).all() or not np.isfinite(y).all():raise ValueError('Invalid oracle inputs')
    lo=p.min(axis=1);hi=p.max(axis=1)
    return np.maximum(np.maximum(lo-y,y-hi),0.),lo,hi


def main():
    review=OUT/'verified_review.json';r=json.loads(review.read_text());trace=BASE/'reheat_input_trace/public_trace.npz'
    if r['status']!='complete_verified' or r['arrays_sha256']!=sha(OUT/'shadow_readout.npz'):raise ValueError('Unverified readout')
    plan=dict(source_sha256=sha(__file__),test_sha256=sha(REPO/'reports/scripts/test_round2_readout_envelope.py'),
        readout_review_sha256=sha(review),trace_sha256=sha(trace),parent_sha256=sha(PARENT),
        method='PosthocdiagnosticAFTERfixedreadoutscoring. Onexactlythe1032appliedregioninputs,oraclelowerbound=distance(realizedpublictarget,[min21expert,max21expert]). Any nonnegative normalizedmixture lieswithinthisinterval,so cannotbeatthissamplewisebound. Targets areusedONLYforunattainableoracleanalysis,neverforweights/groups/modelchoice. Compareboundtofixedreceivedtrend onSAMEmask. Notnewpredictions,noiseestimate,independentvalidation/controlclaim.')
    lock=OUT/'envelope_protocol.json';expected=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Oracle diagnostic differs')
    if not lock.exists():write(lock,expected)
    with np.load(trace,allow_pickle=False) as a:expert=a['expert_temperature'][:,:,1:]
    with np.load(OUT/'shadow_readout.npz',allow_pickle=False) as a:mask=a['applied'];pred=a['predictions']
    with np.load(PARENT,allow_pickle=False) as a:target=a['targets'];trend=a['predictions'][:,1]
    bound,lo,hi=convex_error_bound(expert[mask],target[mask]);old=abs(pred[:,0][mask]-target[mask]);new=abs(pred[:,2][mask]-target[mask]);trend_error=abs(trend[mask]-target[mask])
    if np.any(bound>old+1e-10) or np.any(bound>new+1e-10):raise ValueError('Convex-mixture bound invalid')
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(lock),readout_review_sha256=sha(review),
        active_region_steps=int(mask.sum()),oracle_lower_bound_mae_K=float(bound.mean()),old_weights_mae_K=float(old.mean()),
        grouped_mae_K=float(new.mean()),received_trend_mae_K=float(trend_error.mean()),target_outside_expert_hull=int(np.sum(bound>1e-10)),
        mean_hull_width_K=float(np.mean(hi-lo)),any_convex_mix_can_match_observed_trend_mae=bool(bound.mean()<=trend_error.mean()),
        interpretation='An oracle with realized future sensor targets is not deployable. The bound applies only to the fixed21expertbank,exactmask and exposedtrace; it does not rule out better experts, otherbuildingdata, signedextrapolation or newlearning/control. No gate relaxed or modelselected.')
    write(OUT/'convex_envelope_review.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()

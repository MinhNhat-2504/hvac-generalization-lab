"""Posthoc audit of saved predictive evidence; no new rollout or controller.

The saved schema cannot identify the full nonlinear input design. Old public
feature projections below are descriptive, not new fitted thermal predictors.
"""
import json
import numpy as np
from run_round2_room_dynamics import REPO,CASES,sha,write

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'reheat_identifiability'


def summarize(values):
    x=np.asarray(values,dtype=float).reshape(-1)
    if not np.isfinite(x).all():raise ValueError('Nonfinite statistic')
    return dict(n=int(x.size),mean=float(x.mean()) if x.size else None,
        median=float(np.median(x)) if x.size else None,p90=float(np.quantile(x,.9)) if x.size else None)


def weight_diagnostic(loss):
    loss=np.asarray(loss,dtype=float)
    if loss.ndim!=2 or loss.shape[1]!=21 or not np.isfinite(loss).all():raise ValueError('Invalid hypothesis loss')
    logits=-(loss-loss.min(axis=1,keepdims=True))/.01
    w=np.exp(np.maximum(logits,-700));w/=w.sum(axis=1,keepdims=True)
    return dict(effective_hypotheses=summarize(1/np.sum(w*w,axis=1)),
        maximum_weight=summarize(w.max(axis=1)),
        score_range_over_fixed_temperature=summarize(np.ptp(loss,axis=1)/.01))


def residual_variation(target,nuisance):
    """Centered OLS residual fraction, descriptive on these same samples.

    No target labels/temperature errors or future outcomes enter this design.
    High explained variation is association, not proof of confounding cause.
    """
    y=np.asarray(target,dtype=float);x=np.asarray(nuisance,dtype=float)
    if y.ndim!=1 or x.ndim!=2 or len(y)!=len(x) or not np.isfinite(y).all() or not np.isfinite(x).all():raise ValueError('Invalid projection')
    if len(y)<max(24,2*(x.shape[1]+1)):return dict(status='insufficient_rows',n=len(y))
    y=y-y.mean();x=x-x.mean(axis=0);scale=np.linalg.norm(x,axis=0)
    energy=float(y@y)
    if energy<=1e-16:return dict(status='no_proxy_variation',n=len(y))
    nonconstant=scale>1e-12;x=x[:,nonconstant]/scale[nonconstant]
    coef,_,rank,_=np.linalg.lstsq(x,y,rcond=1e-10)
    residual=y-x@coef
    return dict(status='descriptive_projection',n=len(y),nuisance_rank=int(rank),
        residual_energy_fraction=float((residual@residual)/energy),
        reheat_difference_rms=float(np.sqrt(energy/len(y))))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=BASE/'online_reheat/verified_review.json';review=json.loads(parent.read_text())
    if review['status']!='complete_verified':raise ValueError('Unverified parent')
    online_protocol=json.loads((parent.parent/'protocol.json').read_text())
    if review['protocol_sha256']!=sha(parent.parent/'protocol.json'):raise ValueError('Parent protocol differs')
    for n,digest in online_protocol['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Parent source differs')
    inputs={};cases=[];all_effective=[];all_error=[];all_spread=[]
    plan=dict(source_sha256=sha(__file__),test_sha256=sha(REPO/'reports/scripts/test_analyze_round2_reheat_identifiability.py'),
        parent_sha256=sha(parent),
        analysis='Posthoc,allfourcases;noforecastmodel/gate/gridchange. Reconstruct terminal21shapeweights withunchangedtemperature.01K^2;effective1/sum(w^2),maxweight,lossrange/temperature. Compare saved pointwiseweightedspread with observed one-stepabsoluteerror onburn>=288,occupied-reheat andready;notcoverageofa calibratedconfidenceinterval. Auditmissingrawdose/perexpertprediction/covariance. Separate OLD publicproxy diffprojection oversharedorigins2..881:stablefanon,bothoccupied,exactpubliccomfort/headcount,atleastonepositiveoldreheatfeature;unadjustedandnuisance-adjusted variation. Nuisancelevels/differences aretrend,fastgap,slowgap,outsidegap,airinput,flow (12columns);min26rows;nooutcome inprojection. No sensor-noise estimate,thresholdidentification or causalclaim.',
        scope='Saved exposed-data diagnostic only; insufficient logged design must remain explicit. No new simulation, parameter selection, private state or notebook.')
    lock=OUT/'protocol.json';proposal=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=proposal:raise ValueError('Diagnostic plan differs')
    if not lock.exists():write(lock,proposal)
    for c in CASES:
        key='__'.join(c);meta=parent.parent/(key+'.json');m=json.loads(meta.read_text());file=meta.with_suffix('.npz')
        if sha(meta)!=review['inputs'][key] or sha(file)!=m['arrays_sha256']:raise ValueError('Online replay differs')
        inputs[str(file.relative_to(REPO)).replace('\\','/')]=sha(file)
        with np.load(file,allow_pickle=False) as a:
            ready=(a['count']>=48)&(a['excited']>=8);terminal=weight_diagnostic(a['loss'][ready,1:]) if ready.any() else None
            if ready.any():
                loss=a['loss'][ready,1:];w=np.exp(-(loss-loss.min(axis=1,keepdims=True))/.01);w/=w.sum(axis=1,keepdims=True)
                all_effective.extend(1/(w*w).sum(axis=1))
            mask=(a['index']>=288)[:,None]&a['occupied'][:,None]&a['heating']&a['ready']
            error=abs(a['predictions'][:,4]-a['targets'])[mask];spread=a['spread_K'][mask]
            all_error.extend(error);all_spread.extend(spread)
            dispersion=dict(active_region_steps=int(mask.sum()),absolute_error_K=summarize(error),weighted_spread_K=summarize(spread),
                fraction_error_above_max_3spread_001K=float(np.mean(error>np.maximum(3*spread,.01))) if error.size else None)
            missing=[name for name in ('raw_public_valve_water_pressure_airflow','per_shape_dose_trace','per_expert_preupdate_prediction','gain_covariance','eligible_update_trace') if name not in a.files]
        # These archived features use an older unaligned context definition.
        # They are NOT the new nonlinear doses and cannot replace missing logs.
        reg=BASE/'forecast_regimes'/(key+'.npz');regmeta=json.loads(reg.with_suffix('.json').read_text())
        if sha(reg)!=regmeta['arrays_sha256'] or not regmeta['exact_prediction_and_target_replay']:raise ValueError('Regime feature provenance differs')
        sched=BASE/'schedule_forcing'/(key+'.npz');smeta=json.loads(sched.with_suffix('.json').read_text())
        if sha(sched)!=smeta['arrays_sha256']:raise ValueError('Schedule provenance differs')
        for p in (reg,sched):inputs[str(p.relative_to(REPO)).replace('\\','/')]=sha(p)
        with np.load(reg,allow_pickle=False) as a,np.load(sched,allow_pickle=False) as b:
            ix=b['index'];x=a['features'][:len(ix)];fan=a['fan_state'][:len(ix)]
            if not np.array_equal(a['index'][:len(ix)],ix):raise ValueError('Archive indices differ')
            head=x[:,:,10];mode=b['age_mode'];heat=x[:,:,6];nuisance_cols=[1,2,3,4,5,7]
            region=[]
            for z in range(x.shape[1]):
                mask=(ix[1:]>=288)&(fan[1:,z]==2)&(fan[:-1,z]==2)&(head[1:,z]>0)&(head[:-1,z]>0)&(head[1:,z]==head[:-1,z])&(mode[1:]==mode[:-1])&((heat[1:,z]>1e-5)|(heat[:-1,z]>1e-5))
                h=np.diff(heat[:,z])[mask];background=x[:,z,nuisance_cols]
                delta=np.diff(background,axis=0)[mask]
                level=background[1:][mask]
                region.append(dict(region=z,known_other_inputs=residual_variation(h,delta[:,[3,4,5]]),
                    background_history=residual_variation(h,np.column_stack([delta,level]))))
        cases.append(dict(case=key,terminal_ready_regions=int(ready.sum()),terminal_weights=terminal,dispersion=dispersion,
            missing_identification_trace=missing,legacy_proxy_regions=region,
            legacy_feature_limit='Old unaligned public feature definition; not the actual21shape design. Descriptive in-sample projection only.'))
    error=np.asarray(all_error);spread=np.asarray(all_spread)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(lock),parent_review_sha256=sha(parent),inputs=inputs,
        terminal_effective_hypotheses=summarize(all_effective),active_occupied_reheat_error_K=summarize(error),weighted_spread_K=summarize(spread),
        fraction_error_above_max_3spread_001K=float(np.mean(error>np.maximum(3*spread,.01))) if error.size else None,
        cases=cases,exact_nonlinear_identifiability_established=False,
        conclusion='Saved outputs do not establish separation of physical saturation threshold from thermal background. Terminal mixing, error/spread and OLDproxy associations can be audited; full nonlinear design/rank/causal identification cannot be reconstructed without missing per-frame public-input and expert traces. Weak concentration can reflect fixed weighting scale and gain/shape compensation, not proof of no physical saturation or no possible identification.')
    write(OUT/'verified_review.json',result)
    print(json.dumps({k:result[k] for k in ('status','terminal_effective_hypotheses','active_occupied_reheat_error_K','weighted_spread_K','fraction_error_above_max_3spread_001K')},indent=2))


if __name__=='__main__':main()

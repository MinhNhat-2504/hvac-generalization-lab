"""Independent checks on saved groups/input-time causality, not efficacy."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write

ROOT=REPO/'experiments/round2/analysis'
OUT=ROOT/'reheat_group_manager'


def main():
    plan=json.loads((OUT/'protocol.json').read_text());run=json.loads((OUT/'run_review.json').read_text())
    for n,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Manager source differs')
    if run['protocol_sha256']!=sha(OUT/'protocol.json') or run['arrays_sha256']!=sha(OUT/'manager_trace.npz') or run['events_sha256']!=sha(OUT/'fits_and_events.json'):raise ValueError('Manager evidence differs')
    if plan['helper_sha256']!=sha(REPO/'reports/scripts/round2_reheat_groups.py'):raise ValueError('Frozen helper differs')
    trace=ROOT/'reheat_input_trace/public_trace.npz'
    if sha(trace)!=plan['input_sha256']:raise ValueError('Public input differs')
    event_data=json.loads((OUT/'fits_and_events.json').read_text());fits={(r['index'],r['region']):r['fit'] for r in event_data['fits']}
    with np.load(trace,allow_pickle=False) as a:ix=a['index'];h=np.diff(a['dose'][:,:,1:,3],axis=0);s=a['stratum']
    with np.load(OUT/'manager_trace.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
    if not np.array_equal(ix[1:],data['index']):raise ValueError('Input indices differ')
    active=data['active'];n=active.shape[1];current={};banned=[set() for _ in range(n)];post_violations=0;max_post=0.;max_static=0.;checked_pairs=0
    event_map={(r['index'],r['region']):r for r in event_data['events']}
    for k,i in enumerate(data['index']):
        for z in range(n):
            if (i,z) in fits:
                fit=fits[i,z]
                if fit['latest_fit_origin'] is not None and fit['latest_fit_origin']>=i:raise ValueError('Current/future input entered fit')
                current[z]=fit
            event=event_map.get((int(i),z))
            if event:
                for pair in event['new_bans']:banned[z].add(tuple(pair))
            d=data['dynamic_groups'][k,z];b=data['static_groups'][k,z]
            if not active[k,z]:
                if np.any(d!=-1) or data['dynamic_pair_uses'][k,z]:raise ValueError('Unresolved fallback falsely grouped')
                continue
            if not data['eligible'][k,z]:raise ValueError('Invalid-context manager active')
            fit=current[z]
            for pair in fit['pairs']:
                l,r=pair['left'],pair['right'];used=d[l]>=0 and d[l]==d[r];baseline=b[l]>=0 and b[l]==b[r]
                contrast=abs(h[k,z,r]-pair['positive_scale']*h[k,z,l]-pair['nuisance_coefficients'][0])/pair['training_residual_rms']
                if used:
                    checked_pairs+=1;max_post=max(max_post,float(contrast));post_violations+=contrast>.01
                    if (l,r) in banned[z] or not baseline:raise ValueError('Banned/unsupported pair reused')
                if baseline:max_static=max(max_static,float(contrast))
    if post_violations:raise ValueError('Manager exposed invalid current-input pair')
    if not np.array_equal(data['new_bans'].sum(axis=0),np.array(event_data['terminal_banned_pairs'])):raise ValueError('Permanent ban accounting differs')
    dyn_pairs=int(data['dynamic_pair_uses'].sum());stat_pairs=int(data['static_pair_uses'].sum())
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),run_review_sha256=sha(OUT/'run_review.json'),
        arrays_sha256=sha(OUT/'manager_trace.npz'),events_sha256=sha(OUT/'fits_and_events.json'),
        metrics=dict(input_origins=len(data['index']),regions=n,eligible_region_inputs=int(data['eligible'].sum()),active_region_inputs=int(active.sum()),
            dynamic_pair_uses=dyn_pairs,static_pair_uses=stat_pairs,retained_pair_use_fraction=dyn_pairs/stat_pairs if stat_pairs else None,
            dynamic_detected_pair_events=int(data['dynamic_alerts'].sum()),static_repeated_pair_alerts=int(data['static_alerts'].sum()),
            newly_banned_region_pairs=int(data['new_bans'].sum()),regions_with_bans=int(np.count_nonzero(data['new_bans'].sum(axis=0))),
            dynamic_postcheck_violations=int(post_violations),maximum_dynamic_postcheck_relative_contrast=max_post,maximum_static_relative_contrast=max_static,
            dynamic_group_count_median=float(np.median([len(set(row[row>=0])) for row in data['dynamic_groups'][active]])) if active.any() else None,
            static_group_count_median=float(np.median([len(set(row[row>=0])) for row in data['static_groups'][active]])) if active.any() else None),
        checks=dict(strict_past_fits=True,unresolved_fallback_checked=True,no_banned_pair_reused=True,dynamic_groups_subset_of_static=True,retained_pairs_checked=checked_pairs),
        qualification='Behavior/invariant verification only. Zero postcheck violations is enforced by the rule, not an empirical forecast/comfort improvement. No temperature outcome, weights, learner/control/notebook changes or independent validation.')
    write(OUT/'verified_review.json',result);print(json.dumps(dict(metrics=result['metrics'],checks=result['checks']),indent=2))


if __name__=='__main__':main()

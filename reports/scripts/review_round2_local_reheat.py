"""Independent arithmetic/support audit for the post-hoc local-dose diagnosis."""
import json
import numpy as np
from run_round2_grouped_reheat import REPO,OUT as PARENT,sha,write

OUT=REPO/'experiments/round2/analysis/grouped_reheat_diagnostic'

def main():
    plan=json.loads((OUT/'protocol.json').read_text());r=json.loads((OUT/'verified_review.json').read_text())
    for name,digest in plan['sources'].items():assert sha(REPO/'reports/scripts'/name)==digest
    for name,digest in plan['inputs'].items():assert sha(PARENT/name)==digest
    assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['source_sha256']==sha(REPO/'reports/scripts/diagnose_round2_grouped_reheat.py')
    assert r['figure_sha256']==sha(OUT/'six_regressions.pdf')
    with np.load(PARENT/'out_of_building_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    distance=abs(a['x'][:,8]-a['x'][:,2]);local=(distance>1e-12)&(distance<=.1+1e-12)
    def direct(mask):
        return {n:float(np.mean([np.mean(abs(a['prediction_'+n][mask&(a['building']==b)]-a['y'][mask&(a['building']==b)])) for b in sorted(set(a['building'][mask]))])) for n in ('zero','linear','saturating')}
    for name,mask in [('all',np.ones(len(local),bool)),('arrival',a['window']=='arrival'),('unoccupied',a['window']=='unoccupied'),('phoenix',a['climate']=='phoenix')]:
        for subset,sel in [('all_doses',np.ones(len(local),bool)),('local_nonzero',local)]:
            expected=direct(mask&sel);actual=r['summaries'][f'{name}/{subset}/all_horizons']
            assert actual['rows']==int((mask&sel).sum())
            for n in expected:assert abs(expected[n]-actual['mae'][n])<1e-12
    # Recompute per-checkpoint errors and nearest doses without importing the
    # diagnostic's aggregation functions. Zero support must remain missing.
    local_bad=nearest_bad=0;support=0
    for state in r['checkpoints']:
        case,origin=state['checkpoint'].split('@');match=(a['case']==case)&(a['origin']==int(origin));nonzero=distance[match&(distance>1e-12)]
        nearest=match&(abs(distance-nonzero.min())<=1e-12)
        for label,mask in [('all_doses',match),('local',match&local),('nearest',nearest)]:
            s=state[label];assert s['rows']==int(mask.sum())
            if not np.any(mask):assert s['mae'] is None;continue
            for n in ('zero','linear','saturating'):assert abs(s['mae'][n]-np.mean(abs(a['prediction_'+n][mask]-a['y'][mask])))<1e-12
        support+=state['local']['rows']>0
        local_bad+=state['local']['rows']>0 and state['local']['saturating_minus_linear_K']>1e-12
        nearest_bad+=state['nearest']['saturating_minus_linear_K']>1e-12
    assert support==r['local_supported_checkpoints']==15 and local_bad==len(r['local_regressed_checkpoints'])==9 and nearest_bad==16
    b7=[d for d in r['doses'] if d['checkpoint']=='building_train_7__phoenix_3@852' and 1e-12<abs(d['delta'])<=.1+1e-12]
    assert len(b7)==2 and all(d['flat_all_horizons'] for d in b7)
    stats=dict(local_supported=support,missing_local=29-support,local_regressions=local_bad,nearest_regressions=nearest_bad,
        local_vs_zero_regression_percent=100*(r['summaries']['all/local_nonzero/all_horizons']['mae']['saturating']/r['summaries']['all/local_nonzero/all_horizons']['mae']['zero']-1),
        unoccupied_local_vs_linear_regression_percent=100*(r['summaries']['unoccupied/local_nonzero/all_horizons']['mae']['saturating']/r['summaries']['unoccupied/local_nonzero/all_horizons']['mae']['linear']-1),
        b7_phoenix_unoccupied_flat_local_candidates=[d['candidate'] for d in b7])
    audit=dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),statistics=stats,
        conclusion='Global predictive qualification does not qualify local control. Local saturation is worse than zero-effect prediction overall and worse than linear while unoccupied; four of six prior regression states lack local support. Phoenix local linear-vs-saturating ordering changes under checkpoint-balanced weighting. No causal attribution or controller gate from post-hoc bins.',
        next='Collect separately locked candidate-minus-reference local perturbations, retain zero/sham and clipped-boundary duplicates explicitly; do not retune the frozen models on this diagnosis or use private telemetry as learning inputs.')
    write(OUT/'independent_audit.json',audit)
    p=REPO/'reports/ROUND2_LOCAL_REHEAT_DIAGNOSTIC_20261203.md'
    marker='## Interpretation after independent audit'
    text=p.read_text(encoding='utf-8').split(marker)[0].rstrip()
    text+='\n\n'+marker+'\n\n'+audit['conclusion']+'\n\n'
    text+=f'Local saturation MAE is {stats["local_vs_zero_regression_percent"]:.2f}% worse than zero effect; unoccupied local MAE is {stats["unoccupied_local_vs_linear_regression_percent"]:.2f}% worse than linear. At B7/Phoenix/unoccupied origin 852, the two local candidates (0.10 and 0.25, reference about 0.18845) have zero stored public-label contrasts at every horizon, yet the response models predict changes. This locates a mismatch; it does not identify the physical cause or a universal saturation threshold.\n\n'
    text+=audit['next']+'\n'
    p.write_text(text,encoding='utf-8');print(json.dumps(stats,indent=2))

if __name__=='__main__':main()

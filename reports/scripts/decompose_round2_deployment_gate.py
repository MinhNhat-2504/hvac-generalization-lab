"""Post-test diagnosis of missed responses versus conditional amplitude error."""
import json
from pathlib import Path
import numpy as np
from run_round2_deployment_gate import OUT as PARENT,REPO,read,sha,write,verify
from round2_gate_error_components import account,classify

OUT=PARENT.parent/'deployment_error_components_20261204'

def lock():
    verify();OUT.mkdir(parents=True,exist_ok=True)
    sources=('round2_gate_error_components.py','test_round2_gate_error_components.py','decompose_round2_deployment_gate.py','audit_round2_deployment_components.py')
    plan=dict(parent_review_sha256=sha(PARENT/'verified_review.json'),parent_audit_sha256=sha(PARENT/'independent_audit.json'),predictions_sha256=sha(PARENT/'predictions.npz'),model_sha256=sha(PARENT/'model.json'),
        sources={n:sha(REPO/'reports/scripts'/n) for n in sources},
        status='post_test_diagnostic_plan',scope='All110 delivered doses and all17checkpoints in the already examined9case cohort. No model fit, threshold change, parameter search, new rollout or independent-confirmation claim. Public temperature contrasts only; private telemetry not read.',
        accounting='Unique-dose active=max abs5..30min public contrast>1e-4K; frozen ensemble score>=.5. Four confusion cells partition every row. Recompute equal-building weights WITHIN every group; contributions use common group denominator, not conditional renormalization. Sum cell contributions recovers exact group MAE. FN/TN primary equals zero, so their excess versus zero is exactly0. FP and TP conditional-amplitude changes explain all primary-minus-zero differences.',
        groups='Overall, every building/window/climate, every individual checkpoint, six physical horizons; checkpoint-balanced sensitivity for overall/building/window/climate. Report all confusion cells, per-dose errors and signed/absolute response shapes, not only worst cases.',
        diagnostics='Ground-truth gate plus unchanged amplitude and ground-truth amplitude plus frozen gate are NONDEPLOYABLE diagnostic replacements using future labels, not trained improvements or achievable bounds. A correct active classifier can worsen MAE if conditional amplitude is wrong. No oracle policy or comfort claim.',
        thresholds='Keep parent active label1e-4K and gate.5 unchanged. Signed direction counts only where abs true horizon response>1e-4K; over/under magnitude comparisons separately, with1e-12 arithmetic tolerance. No ratio selected near zero. No confidence intervals treating dependent doses/horizons as independent.')
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==plan
    else:write(p,plan)
    return plan

def main():
    plan=lock();parent=read(PARENT/'verified_review.json')
    assert read(PARENT/'independent_audit.json')['parent_review_sha256']==sha(PARENT/'verified_review.json')
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{b}' for c,o,b in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])
    active,positive,cells=classify(a['y'],a['score_primary'],ids)
    np.testing.assert_array_equal(a['prediction_primary'],np.where(positive,a['prediction_ungated'],0.))
    groups={'overall':np.ones(len(ids),bool)}
    for field in ('building','window','climate'):
        for v in sorted(set(a[field])):groups[field+':'+v]=a[field]==v
    for s in sorted(set(states)):groups['state:'+s]=states==s
    for h in sorted(set(a['x'][:,9])):groups['horizon:'+str(int(h))]=a['x'][:,9]==h
    results={};balanced={}
    for key,m in groups.items():
        results[key]=account(a['y'][m],a['prediction_ungated'][m],a['score_primary'][m],ids[m],a['building'][m])
        if key in parent['metrics']:
            for n in ('zero','primary','ungated'):assert abs(results[key]['totals_K'][n]-parent['metrics'][key]['mae'][n])<1e-12
            balanced[key]=account(a['y'][m],a['prediction_ungated'][m],a['score_primary'][m],ids[m],a['building'][m],states[m])
            for n in ('zero','primary','ungated'):assert abs(balanced[key]['totals_K'][n]-parent['checkpoint_balanced'][key][n])<1e-12
    doses=[]
    for key in sorted(set(ids)):
        m=ids==key;y=a['y'][m];amp=a['prediction_ungated'][m];real=abs(y)>1e-4
        doses.append(dict(dose=key,state=states[m][0],building=a['building'][m][0],window=a['window'][m][0],climate=a['climate'][m][0],cell=cells[m][0],score=float(a['score_primary'][m][0]),
            horizons_min=a['x'][m,9].tolist(),true_effect_K=y.tolist(),amplitude_K=amp.tolist(),primary_K=a['prediction_primary'][m].tolist(),
            conditional_amplitude_mae_K=float(np.mean(abs(amp-y))),zero_mae_K=float(np.mean(abs(y))),primary_mae_K=float(np.mean(abs(a['prediction_primary'][m]-y))),
            signed_error_mean_K=float(np.mean(amp-y)),over_magnitude_rows=int(np.sum(abs(amp)>abs(y)+1e-12)),under_magnitude_rows=int(np.sum(abs(amp)<abs(y)-1e-12)),
            direction_rows=int(real.sum()),opposite_direction_rows=int(np.sum(real&(amp*y<0)))))
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),parent_review_sha256=sha(PARENT/'verified_review.json'),predictions_sha256=sha(PARENT/'predictions.npz'),model_sha256=sha(PARENT/'model.json'),groups=results,checkpoint_balanced=balanced,doses=doses,scope=plan['scope'])
    write(OUT/'verified_review.json',result)
    print(json.dumps({k:results[k] for k in ('overall','window:unoccupied','window:arrival','building:building_2026120404')},indent=2))

if __name__=='__main__':main()

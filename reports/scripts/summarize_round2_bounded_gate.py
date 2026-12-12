"""Describe fixed primary qualification and remaining misses without tuning."""
import json
import numpy as np
from run_round2_bounded_gate import OUT,REPO,sha,write

def main():
    r=json.loads((OUT/'verified_review.json').read_text());assert r['predictions_sha256']==sha(OUT/'test_predictions.npz')
    with np.load(OUT/'test_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);misses=[];positive_states=set()
    for id in sorted(set(ids)):
        mask=ids==id;active=max(abs(a['y'][mask]))>1e-4;positive=a['probability'][mask][0]>=.5
        if active and positive:positive_states.add(id.rsplit('@',1)[0])
        if active and not positive:
            misses.append(dict(dose=id,score=float(a['probability'][mask][0]),actual_public_effect_K=a['y'][mask].tolist(),horizons_minutes=a['x'][mask,9].tolist(),max_effect_K=float(max(abs(a['y'][mask])))))
    m=r['scores']['overall']['mae'];result=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),improvement_percent_vs_zero=100*(1-m['gated']/m['zero']) if m['zero'] else None,misses=misses,detected_active_states=sorted(positive_states),scope='Post-result descriptive summary only. No primary switching, threshold/length-scale/clip change or model refit.',limitations='Active labels occur at only two exposed states; four detected doses share one state. Bounded logistic alone fails and no unbounded nonlinear-vote ablation was predeclared, so necessity of clipping for the nonlinear model is not isolated. Forecast gate pass is not closed-loop comfort or Kaggle evidence.')
    write(OUT/'qualification_summary.json',result)
    p=REPO/'reports/ROUND2_BOUNDED_GATE_20261204.md';text=p.read_text(encoding='utf-8').split('## Qualification and remaining miss')[0].rstrip()
    text+='\n\n## Qualification and remaining miss\n\n'+json.dumps(result,indent=2)+'\n'
    p.write_text(text,encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

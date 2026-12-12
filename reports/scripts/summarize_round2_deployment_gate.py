"""Report every fresh-cohort result and gate without choosing a new primary."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_deployment_gate import OUT,REPO,read,sha,write,verify

def main():
    verify();r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json')
    assert audit['parent_review_sha256']==sha(OUT/'verified_review.json') and audit['status']=='complete_verified'
    names=('zero','ungated','reference_gate','bounded_logit','primary')
    lines=['# Frozen deployment ensemble: new-building validation','',r['scope'],'',
        'Primary qualification: **'+('PASS' if r['passed'] else 'NOT QUALIFIED')+'**. This is valve-effect forecasting, not closed-loop comfort or Kaggle performance.','',
        '## Protocol and collection','',json.dumps(r['summary'],indent=2),'',
        '| Group | Zero | Ungated amplitude | Prior gate | Bounded logistic | Nonlinear primary |','|---|---:|---:|---:|---:|---:|']
    for key,row in r['metrics'].items():lines.append('| '+key+' | '+' | '.join(f'{row["mae"][n]:.8f}' for n in names)+' |')
    lines+=['','## Classification (one vote per unique delivered dose)','','| Variant | TP | FP | TN | FN | Recall | Specificity |','|---|---:|---:|---:|---:|---:|---:|']
    for n,c in r['confusions'].items():
        lines.append('| '+n+' | '+' | '.join(str(c['counts'][k]) for k in ('tp','fp','tn','fn'))+' | '+str(c['recall'])+' | '+str(c['specificity'])+' |')
    lines+=['','## Locked qualification','','| Criterion | Passed |','|---|---|']
    for k,v in r['gates'].items():lines.append(f'| {k} | {v} |')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{b}' for c,o,b in zip(a['case'],a['origin'],a['arm'])]);errors=[]
    for key in sorted(set(ids)):
        mask=ids==key;label=max(abs(a['y'][mask]))>1e-4;score=float(a['score_primary'][mask][0]);positive=score>=.5
        if label!=positive:
            errors.append(dict(dose=key,label_active=bool(label),score=score,max_absolute_effect_K=float(max(abs(a['y'][mask]))),mae_K=float(np.mean(abs(a['prediction_primary'][mask]-a['y'][mask])))))
    lines+=['','## All primary classification errors (descriptive, no model revision)','',json.dumps(errors,indent=2),'',
        'The six member weights, common amplitudes and 0.5 gate were fixed before generation. No test-based member routing, fitting or threshold revision. Weather strips are known; new-building evidence is conditional on structural validity and public eligibility. Correlated doses/horizons are not independent state replicates. Missing active-state support is insufficient evidence. Historical models and Round One evidence remain unchanged.','',
        'Two interface tests pass. Independent mathematics/public-label/metric audit passed. No controller or notebook exported.']
    (REPO/'reports/ROUND2_DEPLOYMENT_GATE_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    groups=['overall',*['window:'+k for k in ('arrival','unoccupied') if 'window:'+k in r['metrics']]];loc=np.arange(len(groups))
    fig,ax=plt.subplots(figsize=(8.4,3.6),layout='constrained')
    for j,(n,color) in enumerate(zip(('zero','reference_gate','bounded_logit','primary'),('#999999','#de8b1c','#3e7eb4','#278b55'))):
        ax.bar(loc+(j-1.5)*.2,[r['metrics'][g]['mae'][n] for g in groups],width=.195,label=n,color=color)
    ax.set_xticks(loc,[g.split(':')[-1] for g in groups]);ax.set_ylabel('Fresh-building valve-effect MAE (K)');ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):fig.savefig(OUT/('deployment_errors.'+ext),dpi=170)
    plt.close(fig)
    write(OUT/'qualification_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),passed=r['passed'],all_classification_errors=errors,figure_sha256=sha(OUT/'deployment_errors.pdf'),visual_review='pending'))
    print('DEPLOYMENT_REPORT_COMPLETE',r['passed'],flush=True)

if __name__=='__main__':main()

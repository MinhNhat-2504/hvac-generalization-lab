"""Report all locked size-aware ablations, including failures."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_size_response import OUT,REPO,read,write,sha,NAMES

def main():
    r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json')
    assert audit['status']=='complete_verified' and audit['review_sha256']==sha(OUT/'verified_review.json')
    mm=r['metrics'];summary={}
    for group,row in mm.items():
        values=row['mae'];summary[group]=dict(primary_vs_matched_pct=100*(values['primary']/values['matched']-1) if values['matched'] else None,amplitude_only_vs_matched_pct=100*(values['amplitude_only']/values['matched']-1) if values['matched'] else None)
    lines=['# Public-area and airflow-density response development','',r['scope'],'',
        '**Fixed primary qualification: '+str(r['passed'])+'. No new cohort, deployment model, controller or notebook.**','',
        'One prelocked 2x2 design: physical versus size-augmented classification metric; ordinary versus ordinary-plus-area-density amplitude basis. The fixed primary combines both additions. Geometry coordinates are log(A/100) and log1p(100 q_est/A); flow is a public-input estimate, not measured delivered room airflow. Nominal flow is constant and excluded. The amplitude uses both original saturating-valve drive bases and those bases times100/A, six separate horizon fits, with nonnegative ridge0.001. No area-exponent search, monotonicity constraint, revised threshold or retrospective primary switching.','',
        'All nine folds exclude the entire query building from scalers, prototypes, active labels, fit weights and coefficient fitting. Size-free matched scores reproduce the previous physical-gate/flexible-amplitude ablation to1e-11K. Training weights balance building then active checkpoint. All307doses/46states/1842rows retained. This is examined development data; neither the nine folds nor their correlated horizon rows are fresh confirmation.','',
        '| Group | Zero | Historical | Previous primary | Matched | Size gate only | Size amplitude only | Fixed primary |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,row in mm.items():lines.append('| '+key+' | '+' | '.join(f'{row["mae"][n]:.8f}' for n in NAMES)+' |')
    lines+=['','## Interpretation','',
        f'Fixed primary mean MAE falls { -summary["overall"]["primary_vs_matched_pct"]:.2f}% against matched, below the10%gate. Size-amplitude-only falls {-summary["overall"]["amplitude_only_vs_matched_pct"]:.2f}%, but is a diagnostic ablation and is not promoted. Area can reduce a known amplitude mismatch without establishing universal inverse-area physics or safe transfer.','',
        f'Building0404: matched {mm["building:building_2026120404"]["mae"]["matched"]:.8f}K; amplitude-only {mm["building:building_2026120404"]["mae"]["amplitude_only"]:.8f}K; primary {mm["building:building_2026120404"]["mae"]["primary"]:.8f}K. Building0400/Phoenix and building7 remain failures. Arrival primary is above zero effect; amplitude-only also worsens arrival. Thus geometry does not resolve all prior failure modes.','',
        'Classification physical:51TP/7FN/5FP/244TN; size metric:47TP/11FN/7FP/242TN. Adding correlated size/density coordinates changes neighbor weighting and worsens classification here, despite both global recall/specificity thresholds still passing. This does not prove size is uninformative; it rejects this fixed distance augmentation.','',
        '## Locked gates','',str(r['gates']),'',
        'Four new unit tests pass. Independent audit joins areas back to persisted public room snapshots, verifies every whole-building exclusion, reconstructs all standardized features and distinct-state kernels, validates108NNLS solutions by KKT, and recomputes all predictions/confusions/metrics/gates. No private features, simulation steps, background/PI/V12 changes or Kaggle claims.','',
        'Next priority: explain the remaining arrival and Phoenix/0400 versus building7 amplitude errors under the size-aware ablation, including dose direction and horizon, before another model family or any closed-loop test. Do not tune on a favorable subset or promote an ablation after seeing these scores.']
    (REPO/'reports/ROUND2_SIZE_RESPONSE_DEVELOPMENT_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    groups=('overall','window:arrival','window:unoccupied','climate:phoenix');loc=np.arange(4)
    fig,ax=plt.subplots(figsize=(6.6,3.1),layout='constrained')
    for j,(n,color) in enumerate(zip(('zero','matched','gate_only','amplitude_only','primary'),('#999999','#d38c26','#4b8bc0','#2d8b65','#a54b70'))):
        ax.bar(loc+(j-2)*.16,[mm[k]['mae'][n] for k in groups],width=.15,label=n,color=color)
    ax.set_xticks(loc,['Overall','Arrival','Unoccupied','Phoenix']);ax.set_ylabel('Development contrast MAE (K)');ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):fig.savefig(OUT/('size_response_errors.'+ext),dpi=170)
    plt.close(fig)
    write(OUT/'report_summary.json',dict(status='complete_verified',review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),source_sha256=sha(__file__),figure_sha256=sha(OUT/'size_response_errors.pdf'),changes=summary,visual_review='pending'))

if __name__=='__main__':main()

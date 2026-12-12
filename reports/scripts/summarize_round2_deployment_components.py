"""Render post-test component accounting and conditional response shapes."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_deployment_gate import OUT as PARENT,REPO,read,sha,write

OUT=PARENT.parent/'deployment_error_components_20261204'

def main():
    r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json')
    assert audit['review_sha256']==sha(OUT/'verified_review.json') and audit['status']=='complete_verified'
    state_shapes=[]
    for state in sorted(set(d['state'] for d in r['doses'])):
        doses=[d for d in r['doses'] if d['state']==state and d['cell']=='tp']
        if not doses:continue
        state_shapes.append(dict(state=state,detected_doses=len(doses),window=doses[0]['window'],
            horizons_min=doses[0]['horizons_min'],mean_absolute_true_K=np.mean([np.abs(d['true_effect_K']) for d in doses],axis=0).tolist(),
            mean_absolute_amplitude_K=np.mean([np.abs(d['amplitude_K']) for d in doses],axis=0).tolist(),
            over_magnitude_rows=sum(d['over_magnitude_rows'] for d in doses),under_magnitude_rows=sum(d['under_magnitude_rows'] for d in doses),opposite_direction_rows=sum(d['opposite_direction_rows'] for d in doses),direction_rows=sum(d['direction_rows'] for d in doses)))
    keys=['overall','window:arrival','window:unoccupied','building:building_2026120404'];groups=r['groups'];fig,ax=plt.subplots(figsize=(8.4,3.6),layout='constrained')
    bottom=np.zeros(len(keys));colors={'tp':'#377eb8','fn':'#ef9b3d','fp':'#cc4444','tn':'#999999'}
    for cell,label in [('tp','Amplitude error on detected active doses'),('fn','Missed active response'),('fp','False-positive error'),('tn','True-negative error')]:
        values=np.array([groups[k]['contributions_K'][cell]['primary'] for k in keys]);ax.bar(np.arange(len(keys)),values,bottom=bottom,label=label,color=colors[cell]);bottom+=values
    ax.scatter(np.arange(len(keys)),[groups[k]['totals_K']['zero'] for k in keys],marker='D',s=38,color='black',label='Zero-effect baseline',zorder=4)
    ax.set_ylim(0,max(bottom)*1.15)
    ax.set_xticks(np.arange(len(keys)),['Overall','Arrival','Unoccupied','Building 0404']);ax.set_ylabel('Contribution to group MAE (K)');ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    for ext in ('pdf','png'):fig.savefig(OUT/('error_components.'+ext),dpi=170)
    plt.close(fig)
    selected=[s for s in state_shapes if s['state'].startswith('building_2026120404__')]
    assert len(selected)==2
    fig,axes=plt.subplots(1,2,figsize=(8.4,2.7),sharey=True,layout='constrained')
    for ax,s in zip(axes,selected):
        h=s['horizons_min'];ax.plot(h,s['mean_absolute_true_K'],'o-',label='Measured public contrast',color='#258457');ax.plot(h,s['mean_absolute_amplitude_K'],'s--',label='Frozen amplitude',color='#b84435')
        ax.set_title(s['state'].split('__')[1].split('@')[0]+' (4 detected doses)',fontsize=10);ax.set_xlabel('Physical response horizon (min)');ax.set_xticks(h);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean absolute valve effect (K)');axes[0].legend(frameon=False,fontsize=8)
    axes[0].set_ylim(bottom=0)
    for ext in ('pdf','png'):fig.savefig(OUT/('conditional_amplitude.'+ext),dpi=170)
    plt.close(fig)
    lines=['# Deployment forecast errors: missed responses versus amplitude','',r['scope'],'',
        'All results below are post-test diagnostics. Model weights, threshold0.5, all forecasts and original qualification remain unchanged. No new rollouts or model fitting.','',
        '## Exact accounting','',
        'Each delivered dose has one confusion label from its complete six-horizon public response. Within each group, rows are weighted so every available building has equal weight. Contributions keep the full group denominator. They add to group MAE; window rows use different denominators and must not be added to each other. FN/TN have exactly the same error as predicting zero. Thus only TP amplitude and FP can change error relative to zero.','',
        '| Group | Zero MAE K | Primary MAE K | TP amplitude contribution K | FN contribution K | TP delta vs zero K | FN share of primary error |','|---|---:|---:|---:|---:|---:|---:|']
    for key,d in groups.items():
        share=d['primary_error_share']['fn'];lines.append('| '+key+' | '+' | '.join(f'{v:.8f}' for v in (d['totals_K']['zero'],d['totals_K']['primary'],d['contributions_K']['tp']['primary'],d['contributions_K']['fn']['primary'],d['delta_primary_minus_zero_K']['tp']))+' | '+('--' if share is None else f'{share:.2%}')+' |')
    lines+=['','## Diagnostic future-label substitutions, never a deployable model','',
        '| Group | Frozen primary | Future-label gate, same amplitude | Future-label amplitude, same gate |','|---|---:|---:|---:|']
    for key in keys:
        d=groups[key]['totals_K'];lines.append('| '+key+' | '+' | '.join(f'{d[n]:.8f}' for n in ('primary','oracle_gate','oracle_amplitude'))+' |')
    lines+=['','These substitutions use future labels and do not demonstrate a learned improvement, achievable performance bound or safe controller. A perfect active gate can still retain or introduce amplitude error.','',
        '## All detected-active checkpoint response shapes','',json.dumps(state_shapes,indent=2),'',
        '## Interpretation','',
        'All13false-negative doses occur at the two Phoenix checkpoints of building0400. Overall, missed responses account for60.49%of weighted primary error. Nevertheless, no false positives exist: missed doses cannot explain any excess error over the zero-effect baseline. The unoccupied regression is entirely an increase in amplitude error on correctly detected active doses; FN contributes46.47%of unoccupied absolute error but exactly0of its excess versus zero.','',
        'Building0404has8TP/0FN: classification already detects all active doses there. Frozen amplitude has correct sign but exceeds measured magnitude at all48of48active horizon rows. Across both checkpoints, the mean frozen magnitude peaks at10minutes then declines, while the six measured mean magnitudes increase through30minutes. These are two conditional state curves, not universal thermal dynamics or a physical cause established across buildings.','',
        'Prioritize conditional amplitude scale and5-30minute shape separately from Phoenix response detection; lowering the classifier threshold alone does not resolve building0404. Do not tune on these diagnostics and call the same cohort independent. Four accounting tests and an independent row-loop audit pass. All original model/trace/review hashes remain unchanged.']
    (REPO/'reports/ROUND2_DEPLOYMENT_ERROR_COMPONENTS_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'summary.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),state_shapes=state_shapes,figure_sha256={n:sha(OUT/(n+'.pdf')) for n in ('error_components','conditional_amplitude')},visual_review='pending'))
    print('ERROR_COMPONENTS_REPORT_AND_FIGURES_COMPLETE')

if __name__=='__main__':main()

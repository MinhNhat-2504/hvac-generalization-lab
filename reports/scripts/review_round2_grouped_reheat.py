"""Independent fold/normal-equation audit and diagnostic plot; no parameter edits."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_grouped_reheat import OUT,DATA,REPO,sha,write

def main():
    r=json.loads((OUT/'verified_review.json').read_text());plan=json.loads((OUT/'protocol.json').read_text())
    assert r['protocol_sha256']==sha(OUT/'protocol.json')
    assert r['predictions_sha256']==sha(OUT/'out_of_building_predictions.npz')
    for p,digest in plan['sources'].items():assert sha(REPO/'reports/scripts'/p)==digest
    for p,digest in plan['inputs'].items():assert sha(DATA/p)==digest
    with np.load(OUT/'out_of_building_predictions.npz',allow_pickle=False) as saved:a={k:saved[k] for k in saved.files}
    x=a['x'];y=a['y'];reconstructed={};max_kkt=0.;max_linear=0.
    # Algebraically reconstruct the basis and compare all fitted folds with
    # training-only normal equations (including nonnegative KKT conditions).
    for fold in r['folds']:
        test=a['building']==fold['test'];train=np.isin(a['building'],fold['train'])
        assert np.array_equal(train,~test)
        for name,m in fold['models'].items():
            basis=np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50 * (np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in m['knots']])
            for j,h in enumerate(plan['horizons']):
                tr=train&(x[:,9]==h);te=test&(x[:,9]==h)
                scale=np.maximum(np.sqrt(np.mean(basis[tr]**2,axis=0)),1e-8)
                np.testing.assert_allclose(scale,m['scales'][j],rtol=1e-13,atol=1e-13)
                z=basis[tr]/scale;w=np.array(m['weights'][j]);gradient=z.T@(z@w-y[tr])+plan['alpha']*w
                violation=max(float(np.max(np.maximum(-gradient,0))),float(np.max(abs(gradient[w>1e-8]))) if np.any(w>1e-8) else 0.)
                max_kkt=max(max_kkt,violation);assert violation<1e-7 and np.min(w)>=0
                if name=='linear':
                    expected=max(0,float(z[:,0]@y[tr])/(float(z[:,0]@z[:,0])+plan['alpha']))
                    max_linear=max(max_linear,abs(expected-w[0]));assert abs(expected-w[0])<1e-8
                np.testing.assert_allclose((basis[te]/scale)@w,a['prediction_'+name][te],atol=1e-12,rtol=1e-12)
    checkpoints=[]
    for case,origin in sorted(set(zip(a['case'],a['origin']))):
        mask=(a['case']==case)&(a['origin']==origin)
        e={name:float(np.mean(abs(a['prediction_'+name][mask]-y[mask]))) for name in ('zero','linear','saturating')}
        checkpoints.append(dict(case=str(case),origin=int(origin),window=str(a['window'][mask][0]),**e))
    regressed=sum(s['saturating']>s['linear']+1e-12 for s in checkpoints)
    percentages={k:100*(1-v['saturating']/v['linear']) for k,v in r['scores'].items()}
    audit=dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),protocol_sha256=sha(OUT/'protocol.json'),max_training_kkt_violation=max_kkt,max_linear_closed_form_gap=max_linear,checkpoints=checkpoints,checkpoint_regressions_vs_linear=regressed,improvement_percent_vs_linear=percentages,
        limitations='All folds reuse exposed training collection. No confidence interval or online/deployment claim. The Phoenix response model regresses relative to linear even though it is within the predeclared 5% gate. Frozen background is not a tested absolute forecast here.')
    labels=[b['test'].replace('building_train_','B') for b in r['folds']]
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,groups,titles in ((axs[0],['building:'+f['test'] for f in r['folds']],labels),(axs[1],['overall','window:arrival','window:unoccupied','climate:phoenix'],['Overall','Arrival','Unoccupied','Phoenix'])):
        loc=np.arange(len(groups))
        for i,(name,color) in enumerate((('zero','#aaaaaa'),('linear','#e68613'),('saturating','#3274a1'))):
            ax.bar(loc+(i-1)*.25,[r['scores'][k][name] for k in groups],width=.24,label=name,color=color)
        ax.set_xticks(loc,titles);ax.set_ylabel('Public valve-contrast MAE (K)');ax.spines[['top','right']].set_visible(False)
    axs[0].set_title('Each test building excluded from fitting');axs[1].set_title('Equal-building averages; dependent rows')
    axs[0].legend(frameon=False,fontsize=8)
    for suffix in ('pdf','png'):fig.savefig(OUT/('grouped_response_mae.'+suffix),dpi=170)
    plt.close(fig)
    audit['figure_sha256']=sha(OUT/'grouped_response_mae.pdf');write(OUT/'independent_audit.json',audit)
    p=REPO/'reports/ROUND2_GROUPED_REHEAT_20261203.md'
    with p.open('a',encoding='utf-8') as f:
        f.write(f'\nIndependent algebraic audit passed; maximum training KKT violation {max_kkt:.3g}; linear closed-form gap {max_linear:.3g}. Saturating regresses on {regressed}/{len(checkpoints)} checkpoints versus linear. Phoenix response MAE worsens by {-percentages["climate:phoenix"]:.2f}%; it passes only the predeclared tolerance, not a no-regression claim.\n')
    print(json.dumps(dict(status=audit['status'],regressed_checkpoints=regressed,total_checkpoints=len(checkpoints),improvement_percent=percentages),indent=2))

if __name__=='__main__':main()

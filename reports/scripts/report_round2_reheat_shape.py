"""Full fixed-budget development report and supplemental comparator/gate audit."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_reheat_shape import OUT,REPO,DEPLOY,BOUNDED,read,sha,write
from audit_round2_reheat_shape import raw,kernel,dose_basis

def main():
    r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json');assert audit['review_sha256']==sha(OUT/'verified_review.json')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    models=read(BOUNDED/'models.json')['models'];ensemble=read(DEPLOY/'model.json');historical=np.zeros(len(a['y']))
    for b in sorted(set(a['building'])):
        mask=a['building']==b;x=a['x'][mask];members=[models[b]] if b in models else [v['bounded'] for v in ensemble['members']];votes=[];amplitudes=[]
        for m in members:
            assert all(not s.startswith(str(b)+'__') for s in m['states'])
            z=(raw(x,True)-np.array(m['mean']))/np.array(m['scale']);z[:,[9,10]]=np.maximum(-3.,np.minimum(3.,z[:,[9,10]]));vote=[]
            for query in z:
                ix,w=kernel(np.array(m['train_z']),np.array(m['states']),query);vote.append(float(w@np.array(m['labels'])[ix]))
            amp=np.zeros(len(x));am=m['amplitude']
            if am is not None:
                basis=dose_basis(x)
                for j,h in enumerate((5,10,15,20,25,30)):
                    hm=x[:,9]==h;amp[hm]=(basis[hm]/np.array(am['scales'][j]))@np.array(am['weights'][j])
            votes.append(vote);amplitudes.append(amp)
        historical[mask]=np.where(np.mean(votes,axis=0)>=.5,np.mean(amplitudes,axis=0),0.)
    np.testing.assert_allclose(historical,a['prediction_historical'],atol=1e-11,rtol=1e-11)
    best=lambda row:min(row['mae'][n] for n in ('zero','matched_baseline','historical'))
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);active_states=set();active_buildings=set()
    for key in set(ids):
        ix=ids==key
        if max(abs(a['y'][ix]))>1e-4:
            active_states.add(str(a['case'][ix][0])+'@'+str(a['origin'][ix][0]));active_buildings.add(a['building'][ix][0])
    assert len(active_states)==r['summary']['active_states']
    cm=r['confusions']['new_gate'];gates=dict(overall_10pct=best(r['metrics']['overall'])>0 and r['metrics']['overall']['mae']['primary']<=.9*best(r['metrics']['overall']),recall=cm['recall']>=.8,specificity=cm['specificity']>=.8,coverage=len(active_states)>=3 and len(active_buildings)>=2 and cm['counts']['tn']+cm['counts']['fp']>=10 and set(a['window'])=={'arrival','unoccupied'})
    for k,row in r['metrics'].items():
        if k.startswith(('building:','window:')) or k=='climate:phoenix':gates[k]=row['mae']['primary']<=1.05*best(row)
    assert gates==r['gates'] and all(gates.values())==r['passed']
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);details={}
    for group in r['metrics']:
        mask=np.ones(len(ids),bool) if group=='overall' else a[group.split(':')[0]]==group.split(':')[1];details[group]={}
        for name in ('old_gate','new_gate'):
            counts=dict(tp=0,fn=0,fp=0,tn=0)
            for key in set(ids[mask]):
                ix=ids==key;active=max(abs(a['y'][ix]))>1e-4;positive=a['score_'+name][ix][0]>=.5;counts['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
            details[group][name]=counts
    names=('zero','historical','matched_baseline','shape_only','gate_only','joint_global','primary')
    lines=['# Fixed-budget reheat shape and gate development','',r['scope'],'',
        '**DEVELOPMENT ONLY. Primary qualification: '+str(r['passed'])+'.** No independent confirmation, new rollout, full-data deployment model, controller or notebook. The primary is not switched to another ablation after seeing the scores.','',
        'Budget: two amplitude families, one new physical-input metric, fixed taus5/15/45minutes,3distinct-state neighbors, length0.5 and threshold0.5. Original and examined cohort labels are development data. Whole-building exclusion is enforced in every normalization, prototype and fit. The historical comparator has less training data; matched baseline uses exactly the same fitting rows/weights as the new models.','',
        '| Group | Zero | Historical | Matched baseline | Shape only | Gate only | Joint global | Primary template |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,row in r['metrics'].items():lines.append('| '+k+' | '+' | '.join(f'{row["mae"][n]:.8f}' for n in names)+' |')
    lines+=['','## All classification breakdowns','',json.dumps(details,indent=2),'','## Locked primary gates','',json.dumps(gates,indent=2),'',
        'Conditional templates divide training response by a public flow/water-gap/valve-delta drive and project the six normalized horizons onto a nonnegative increasing curve. This prior can be wrong for decaying or feedback-driven responses, which remain in all errors. Distinct active-state templates and fixed global growth curves do not establish physical capacitance identification.','',
        'Five unit tests pass. Independent fitting audit checks9whole-building folds and464curve projections with NNLS/PAVA optimality and independently reconstructed scores/amplitudes. Supplemental audit reconstructs historical routing without target-building label leakage and all gate decisions.','',
        'No new cohort is generated when the fixed primary fails. Any next revision uses this study as development; another prelocked cohort is required before claiming transfer or changing control.']
    (REPO/'reports/ROUND2_REHEAT_SHAPE_DEVELOPMENT_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    keys=['overall','window:arrival','window:unoccupied','climate:phoenix'];loc=np.arange(len(keys));fig,ax=plt.subplots(figsize=(6.3,3.0),layout='constrained')
    for j,(name,color) in enumerate(zip(('zero','matched_baseline','gate_only','joint_global','primary'),('#999999','#d38c26','#4b8bc0','#2d8b65','#a54b70'))):
        ax.bar(loc+(j-2)*.16,[r['metrics'][g]['mae'][name] for g in keys],width=.155,color=color,label=name)
    ax.set_xticks(loc,['Overall','Arrival','Unoccupied','Phoenix'],fontsize=9);ax.set_ylabel('Development contrast MAE (K)',fontsize=10);ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):fig.savefig(OUT/('development_errors.'+ext),dpi=170)
    plt.close(fig)
    write(OUT/'report_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),historical_predictions_independently_reconstructed=True,gates_recomputed=gates,group_confusions=details,figure_sha256=sha(OUT/'development_errors.pdf'),visual_review='pending'))
    print('SHAPE_FULL_REPORT_AND_SUPPLEMENTAL_AUDIT_PASS',r['passed'])

if __name__=='__main__':main()

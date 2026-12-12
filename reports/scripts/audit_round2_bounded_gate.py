"""Independent bounded-feature, training-only fit, kernel-vote and test audit."""
import csv
import json
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_bounded_gate import OUT,TRAIN,REFERENCE,OLD,ROOT,REPO,sha,write,verify_plan
from audit_round2_response_gate import phi

def amp_predict(m,x):
    out=np.zeros(len(x))
    if m is None:return out
    basis=np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50*(np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in m['knots']])
    for j,h in enumerate((5,10,15,20,25,30)):
        mask=x[:,9]==h;out[mask]=(basis[mask]/np.array(m['scales'][j]))@np.array(m['weights'][j])
    return out

def main():
    verify_plan();r=json.loads((OUT/'verified_review.json').read_text());assert r['source_sha256']==sha(REPO/'reports/scripts/review_round2_bounded_gate.py') and r['predictions_sha256']==sha(OUT/'test_predictions.npz')
    models=json.loads((OUT/'models.json').read_text())['models'];reference=json.loads((REFERENCE/'models.json').read_text())['models'];old=json.loads((OLD/'verified_review.json').read_text())['folds']
    with np.load(TRAIN/'public_local_predictions.npz',allow_pickle=False) as f:tr={k:f[k] for k in f.files}
    with np.load(OUT/'test_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    tids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(tr['case'],tr['origin'],tr['arm'])]);worst=0.
    expected={k:np.zeros(len(a['y'])) for k in ('ungated','reference_gate','bounded_logit','gated','old_linear','old_saturating')};probs={k:np.zeros(len(a['y'])) for k in ('reference_gate','bounded_logit','gated')}
    for b,m in models.items():
        mask=tr['building']!=b;keys=sorted(set(tids[mask]));first=np.array([np.flatnonzero(tids==k)[0] for k in keys]);labels=np.array([max(abs(tr['y'][tids==k]))>1e-4 for k in keys]);raw=phi(tr['x'][first]);mean=raw.mean(0);scale=np.maximum(raw.std(0),1e-8);z=(raw-mean)/scale;z[:,[9,10]]=np.maximum(-3.,np.minimum(3.,z[:,[9,10]]));states=np.array([f'{c}@{o}' for c,o in zip(tr['case'][first],tr['origin'][first])])
        assert b not in set(tr['building'][first]);np.testing.assert_array_equal(m['labels'],labels.astype(float));np.testing.assert_array_equal(m['states'],states);np.testing.assert_allclose(m['mean'],mean,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(m['scale'],scale,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(m['train_z'],z,rtol=1e-12,atol=1e-12)
        assert m['amplitude']==reference[b]['amplitude']
        if m['constant'] is None:
            zz=np.column_stack([np.ones(len(z)),z]);w=np.array(m['weights']);count=np.bincount(labels.astype(int),minlength=2);weight=len(labels)/(2*count[labels.astype(int)]);g=zz.T@(weight*(expit(zz@w)-labels))/len(labels);g[1:]+=w[1:];worst=max(worst,float(max(abs(g))));assert max(abs(g))<1e-5
        else:assert len(set(labels))==1 and m['constant']==float(labels[0])
        test=a['building']==b;x=a['x'][test]
        if not len(x):continue
        tz=(phi(x)-mean)/scale;tz[:,[9,10]]=np.maximum(-3.,np.minimum(3.,tz[:,[9,10]]));linear=np.full(len(x),m['constant']) if m['constant'] is not None else expit(np.column_stack([np.ones(len(x)),tz])@np.array(m['weights']));neighbors=[]
        for query in tz:
            distances=np.linalg.norm(z-query,axis=1)**2/z.shape[1];candidates=[]
            for state in sorted(set(states)):
                ix=np.flatnonzero(states==state);j=ix[np.argmin(distances[ix])];candidates.append((float(distances[j]),str(state),int(j)))
            nearest=sorted(candidates,key=lambda t:(t[0],t[1]))[:3];logw=-np.array([t[0] for t in nearest])/(2*.5**2);weight=np.exp(logw-max(logw));neighbors.append(float(weight@labels[[t[2] for t in nearest]]/sum(weight)))
        prior=reference[b]['classifier'];refscore=np.full(len(x),prior['constant']) if prior['constant'] is not None else expit(np.column_stack([np.ones(len(x)),(phi(x)-np.array(prior['mean']))/np.array(prior['scale'])])@np.array(prior['weights']))
        amp=amp_predict(m['amplitude'],x);expected['ungated'][test]=amp
        for name,p in (('reference_gate',refscore),('bounded_logit',linear),('gated',np.asarray(neighbors))):probs[name][test]=p;expected[name][test]=np.where(p>=.5,amp,0.)
        fold=next(f for f in old if f['test']==b)
        for n,model in fold['models'].items():expected['old_'+n][test]=amp_predict(model,x)
    for n,value in expected.items():np.testing.assert_allclose(value,a['prediction_'+n],atol=1e-12,rtol=1e-12)
    for n,p in probs.items():np.testing.assert_allclose(p,a['probability' if n=='gated' else 'probability_'+n],atol=1e-12,rtol=1e-12)
    doses=0;isolated=0;branches=0
    for case,digest in r['inputs'].items():
        assert sha(OUT/(case+'.json'))==digest;d=json.loads((OUT/(case+'.json')).read_text());previous=json.loads((REFERENCE/(case+'.json')).read_text());assert d['steps']==1458 and d['public_prefix'][:1170]==previous['public_prefix']
        with (ROOT/'results/training'/(case+'__V12.csv')).open() as f:rows=[[float(row[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for row in csv.DictReader(f)]
        for s in d['states']:
            assert s['index']>=1296;ref=s['branches'][0];assert ref['rows'][0]==rows[s['index']];seen=set()
            for br in s['branches']:
                branches+=1;t=br['private_telemetry'][0];rt=ref['private_telemetry'][0];isolated+=all(abs(t[v]['flow_m3s']-rt[v]['flow_m3s'])<=1e-12 and abs(t[v]['sat_K']-rt[v]['sat_K'])<=1e-10 for v in t) and abs(t[s['vav']]['entering_water_K']-rt[s['vav']]['entering_water_K'])<=1e-10
                for field in ('private_physical_temperature_K','public_received_temperature_K'):assert np.isfinite(br[field]).all()
                np.testing.assert_array_equal(br['public_received_temperature_K'][0],ref['public_received_temperature_K'][0])
                command=tuple((k,tuple(v)) for k,v in sorted(br['action'].items()))
                if command in seen:continue
                seen.add(command)
                if abs(br['delta_fraction'])<=1e-12:continue
                doses+=1;mask=(a['case']==case)&(a['origin']==s['index'])&(a['arm']==br['name']);assert mask.sum()==6;np.testing.assert_array_equal(a['y'][mask],np.array(br['public_received_temperature_K'])[1:7,s['target']]-np.array(ref['public_received_temperature_K'])[1:7,s['target']])
    assert doses==r['summary']['unique_doses']
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);active_states=set()
    for n,p in probs.items():
        cm=dict(tp=0,fp=0,tn=0,fn=0)
        for key in sorted(set(ids)):
            mask=ids==key;active=max(abs(a['y'][mask]))>1e-4;positive=p[mask][0]>=.5
            if active:active_states.add(key.rsplit('@',1)[0])
            cm['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
        assert cm==r['confusions'][n]['counts']
    for key,row in r['scores'].items():
        mask=np.ones(len(ids),bool) if key=='overall' else a[key.split(':')[0]]==key.split(':')[1]
        for n in row['mae']:
            err=abs(a['prediction_'+n]-a['y']);actual=np.mean([np.mean(err[mask&(a['building']==b)]) for b in sorted(set(a['building'][mask]))]);assert abs(actual-row['mae'][n])<1e-12
    assert r['passed']==all(r['gates'].values())
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained');groups=['overall',*['window:'+s for s in ('arrival','unoccupied') if 'window:'+s in r['scores']]];loc=np.arange(len(groups));names=('zero','reference_gate','bounded_logit','gated')
    for j,(n,color) in enumerate(zip(names,['#aaa','#e68613','#3274a1','#238b45'])):ax.bar(loc+(j-1.5)*.2,[r['scores'][g]['mae'][n] for g in groups],width=.195,color=color,label=n)
    ax.set_xticks(loc,[g.split(':')[-1] for g in groups]);ax.set_ylabel('New-state contrast MAE (K)');ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    for ext in ('pdf','png'):fig.savefig(OUT/('bounded_gate_errors.'+ext),dpi=170)
    plt.close(fig)
    audit=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),max_bounded_logistic_gradient=worst,amplitude_exactly_preserved=True,new_doses=doses,active_states=sorted(active_states),isolated_first_steps=int(isolated),audited_branches=branches,figure_sha256=sha(OUT/'bounded_gate_errors.pdf'),checks='All six training-only transforms/labels/state prototypes and bounded logistic optimality, exact old amplitude, nonlinear vote formulas, all predictions/unique-dose confusions/group MAEs and new-state reference/dedup/public labels independently reconstructed.')
    write(OUT/'independent_audit.json',audit);print('BOUNDED_GATE_INDEPENDENT_AUDIT',json.dumps(audit),flush=True)

if __name__=='__main__':main()

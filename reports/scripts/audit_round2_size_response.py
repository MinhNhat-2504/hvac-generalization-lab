"""Independent transforms, NNLS optimality, kernels and all-score reconstruction."""
import numpy as np
from run_round2_size_response import OUT,PARENT,GEOMETRY,REPO,read,write,sha,NAMES
from audit_round2_reheat_shape import raw,dose_basis,kernel

def main():
    p=read(OUT/'protocol.json');r=read(OUT/'verified_review.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in p['inputs'].items():assert sha(REPO/n)==h
    assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['model_sha256']==sha(OUT/'fold_models.json') and r['predictions_sha256']==sha(OUT/'predictions.npz')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:
        for k in ('x','y','case','building','window','climate','origin','arm'):np.testing.assert_array_equal(a[k],f[k])
        np.testing.assert_array_equal(a['prediction_historical'],f['prediction_historical']);np.testing.assert_array_equal(a['prediction_previous_primary'],f['prediction_primary'])
        np.testing.assert_allclose(a['prediction_matched'],f['prediction_gate_only'],atol=1e-11,rtol=1e-11)
    lookup={v['state']:v for v in read(GEOMETRY/'verified_review.json')['checkpoints']}
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])
    # Independently join every dose to persisted public room snapshot as well.
    for c,o,A in zip(a['case'],a['origin'],a['area']):
        row=lookup[f'{c}@{o}'];room=read(GEOMETRY/(str(c)+'.json'))['rooms'][row['vav']]
        assert A==room['area_m2']==row['area_m2'] and A>0
    models=read(OUT/'fold_models.json');worst=0.;checks=0
    def transform(x,area,size):
        z=raw(x)
        return np.column_stack([z,np.log(area)-np.log(100.),np.log(1+100*x[:,1]/area)]) if size else z
    for b,fold in models.items():
        train=a['building']!=b;test=~train;x=a['x'][train];y=a['y'][train];area=a['area'][train];st=states[train];keys=ids[train];bs=a['building'][train];m=fold['model']
        assert fold['training_buildings']==sorted(set(bs)) and b not in fold['training_buildings'] and fold['training_ids']==sorted(set(keys))
        ixlist=[np.flatnonzero(keys==key) for key in sorted(set(keys))];first=np.array([ix[0] for ix in ixlist]);labels=np.array([max(abs(y[ix]))>1e-4 for ix in ixlist]);state=st[first]
        np.testing.assert_array_equal(m['labels'],labels);np.testing.assert_array_equal(m['states'],state)
        for name,size in (('physical',False),('size',True)):
            z=transform(x[first],area[first],size);mean=z.mean(0);scale=np.maximum(z.std(0),1e-8);z=(z-mean)/scale
            for k,v in (('mean',mean),('scale',scale),('z',z)):np.testing.assert_allclose(v,m['gate'][name][k],atol=2e-12,rtol=2e-12)
            query=(transform(a['x'][test],a['area'][test],size)-mean)/scale;score=[]
            for q in query:
                ix,w=kernel(z,state,q);score.append(float(w@labels[ix]))
            np.testing.assert_allclose(score,a['score_'+name][test],atol=1e-11,rtol=1e-11)
        active=np.isin(keys,np.array(sorted(set(keys)))[labels]);w=np.zeros(len(x))
        for bb in set(bs[active]):
            ss=set(st[active&(bs==bb)])
            for s in ss:
                mask=active&(bs==bb)&(st==s);w[mask]=1/(len(ss)*sum(mask))
        if active.any():w*=sum(active)/sum(w)
        for name,size in (('ordinary',False),('size',True)):
            z=dose_basis(x);q=dose_basis(a['x'][test])
            if size:z=np.column_stack([z,100*z/area[:,None]]);q=np.column_stack([q,100*q/a['area'][test,None]])
            amp=np.zeros(sum(test))
            for j,h in enumerate((5,10,15,20,25,30)):
                mask=active&(x[:,9]==h);am=m['amplitudes'][name][j]
                if not mask.any():assert am is None;continue
                scale=np.maximum(np.sqrt(np.sum(w[mask,None]*z[mask]**2,axis=0)/sum(w[mask])),1e-8);np.testing.assert_allclose(am['scale'],scale,atol=1e-12,rtol=1e-12)
                coef=np.array(am['weights']);mat=z[mask]/scale;grad=mat.T@(w[mask]*(mat@coef-y[mask]))+.001*coef
                violation=max(float(np.maximum(-grad,0).max()),float(abs(coef*grad).max()));worst=max(worst,violation);checks+=1
                assert min(coef)>=0 and violation<1e-5
                hm=a['x'][test,9]==h;amp[hm]=(q[hm]/scale)@coef
            np.testing.assert_allclose(amp,a['amplitude_'+name][test],atol=1e-11,rtol=1e-11)
    for name,gate,amp in (('matched','physical','ordinary'),('gate_only','size','ordinary'),('amplitude_only','physical','size'),('primary','size','size')):
        np.testing.assert_array_equal(np.where(a['score_'+gate]>=.5,a['amplitude_'+amp],0.),a['prediction_'+name])
    np.testing.assert_array_equal(a['prediction_zero'],0.)
    # Independently recompute group metrics, unique-dose confusion, and gates.
    for group,row in r['metrics'].items():
        mask=np.ones(len(ids),bool) if group=='overall' else a[group.split(':')[0]]==group.split(':')[1]
        for name in NAMES:
            value=np.mean([np.mean(abs(a['prediction_'+name][mask&(a['building']==bb)]-a['y'][mask&(a['building']==bb)])) for bb in set(a['building'][mask])]);assert abs(value-row['mae'][name])<1e-12
    active_states=set();active_buildings=set()
    for name in ('physical','size'):
        cm=dict(tp=0,fp=0,tn=0,fn=0)
        for key in set(ids):
            mask=ids==key;active=max(abs(a['y'][mask]))>1e-4;score=a['score_'+name][mask];assert np.ptp(score)<1e-12;positive=score[0]>=.5
            cm['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
            if active:active_states.add(states[mask][0]);active_buildings.add(a['building'][mask][0])
        rc=r['confusions'][name];assert rc['counts']==cm and rc['recall']==cm['tp']/(cm['tp']+cm['fn']) and rc['specificity']==cm['tn']/(cm['tn']+cm['fp'])
    best=lambda row:min(row['mae'][n] for n in ('zero','historical','previous_primary','matched'))
    cm=r['confusions']['size'];mm=r['metrics'];gates=dict(overall_10pct=best(mm['overall'])>0 and mm['overall']['mae']['primary']<=.9*best(mm['overall']),recall=cm['recall']>=.8,specificity=cm['specificity']>=.8,coverage=len(active_states)>=3 and len(active_buildings)>=2 and cm['counts']['tn']+cm['counts']['fp']>=10 and set(a['window'])=={'arrival','unoccupied'})
    for k,row in mm.items():
        if k.startswith(('building:','window:')) or k=='climate:phoenix':gates[k]=row['mae']['primary']<=1.05*best(row)
    assert gates==r['gates'] and all(gates.values())==r['passed']
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),folds=len(models),doses=len(set(ids)),rows=len(ids),nnls_checks=checks,max_kkt_violation=worst,checks='Public snapshot area joins, all whole-building exclusions/scalers/weights, independent kernels, NNLS KKT, matched parent parity, every amplitude/prediction/confusion/metric/gate; no refit on held-out building.'))
    print('SIZE_INDEPENDENT_AUDIT_PASS',checks,worst)

if __name__=='__main__':main()

"""Independent training-exclusion, KKT, template and prediction audit."""
import numpy as np
from run_round2_reheat_shape import OUT,REPO,read,sha,write,load_data

def raw(x,history=False):
    t,q,ref,sat,water,pressure,people,mode,candidate,_,trend1,trend6=x.T
    gap=np.maximum(water-sat,0.)
    if history:return np.column_stack([t,q,ref,sat,water,pressure,people,mode,candidate,trend1,trend6,candidate-ref,abs(candidate-ref),np.minimum(ref,candidate),np.maximum(ref,candidate),q*gap,q*ref,q*candidate])
    return np.column_stack([q,ref,sat,water,pressure,candidate,candidate-ref,abs(candidate-ref),np.minimum(ref,candidate),np.maximum(ref,candidate),q*gap,q*ref,q*candidate])

def dose_basis(x):
    return np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50.*(np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in (.05,.1,.25,.5,1.)])

def kernel(z,states,query):
    distances=np.linalg.norm(z-query,axis=1)**2/z.shape[1];choices=[]
    for state in sorted(set(states)):
        ix=np.flatnonzero(states==state);j=int(ix[np.argmin(distances[ix])]);choices.append((float(distances[j]),str(state),j))
    choice=sorted(choices,key=lambda p:(p[0],p[1]))[:3];v=-np.array([p[0] for p in choice])/.5;w=np.exp(v-v.max());w/=sum(w)
    return [p[2] for p in choice],w

def main():
    plan=read(OUT/'protocol.json');r=read(OUT/'verified_review.json')
    for n,h in plan['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in plan['inputs'].items():assert sha(REPO/n)==h
    assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['model_sha256']==sha(OUT/'fold_models.json') and r['predictions_sha256']==sha(OUT/'predictions.npz')
    a=load_data();ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);models=read(OUT/'fold_models.json')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:out={k:f[k] for k in f.files}
    for key in a:np.testing.assert_array_equal(a[key],out[key])
    predicted={n:np.zeros(len(ids)) for n in ('zero','matched_baseline','shape_only','gate_only','joint_global','primary')};prob={n:np.zeros(len(ids)) for n in ('old_gate','new_gate')};projection_checks=0;worst_kkt=0.
    for building,fold in models.items():
        train=a['building']!=building;test=~train;x=a['x'][train];y=a['y'][train];b=a['building'][train];st=states[train];keys=ids[train];m=fold['model']
        assert building not in fold['training_buildings'] and fold['training_buildings']==sorted(set(b)) and fold['training_ids']==sorted(set(keys))
        dosekeys=sorted(set(keys));indices=[np.flatnonzero(keys==key)[np.argsort(x[keys==key,9])] for key in dosekeys];first=np.array([ix[0] for ix in indices]);labels=np.array([max(abs(y[ix]))>1e-4 for ix in indices]);state=st[first]
        np.testing.assert_array_equal(labels,m['labels']);np.testing.assert_array_equal(state,m['states'])
        z=raw(x[first]);mean=z.mean(0);scale=np.maximum(z.std(0),1e-8);z=(z-mean)/scale
        hz=raw(x[first],True);hm=hz.mean(0);hs=np.maximum(hz.std(0),1e-8);hz=(hz-hm)/hs;hz[:,[9,10]]=np.maximum(-3.,np.minimum(3.,hz[:,[9,10]]))
        for name,expected in (('mean',mean),('scale',scale),('z',z),('history_mean',hm),('history_scale',hs),('history_z',hz)):np.testing.assert_allclose(expected,m[name],atol=1e-12,rtol=1e-12)
        active=np.isin(keys,np.array(dosekeys)[labels]);weight=np.zeros(len(x))
        for bb in set(b[active]):
            checkpoint=set(st[active&(b==bb)])
            for ss in checkpoint:
                mask=active&(b==bb)&(st==ss);weight[mask]=1/(len(checkpoint)*sum(mask))
        if active.any():weight*=sum(active)/sum(weight)
        def check_nnls(model,design,target,w):
            nonlocal worst_kkt
            scale=np.maximum(np.sqrt(np.sum(w[:,None]*design**2,axis=0)/sum(w)),1e-8);np.testing.assert_allclose(scale,model['scale'],atol=1e-12,rtol=1e-12)
            coef=np.array(model['weights']);matrix=design/scale;gradient=matrix.T@(w*(matrix@coef-target))+.001*coef
            assert min(coef)>=-1e-12;violation=max(float(np.max(np.maximum(-gradient,0))),float(np.max(abs(coef*gradient))))
            worst_kkt=max(worst_kkt,violation);assert violation<1e-5
        basis=dose_basis(x)
        for j,h in enumerate((5,10,15,20,25,30)):
            mask=active&(x[:,9]==h)
            if mask.any():check_nnls(m['flexible'][j],basis[mask],y[mask],weight[mask])
            else:assert m['flexible'][j] is None
        shape=(basis[:,:,None]*(1-np.exp(-x[:,9,None]/np.array([5.,15.,45.]))[:,None,:])).reshape(len(x),15)
        if active.any():check_nnls(m['monotone'],shape[active],y[active],weight[active])
        else:assert m['monotone'] is None
        ai=np.flatnonzero(labels);np.testing.assert_array_equal(ai,m['active_indices']);curves=np.array(m['active_curves']).reshape(-1,6)
        for j,k in enumerate(ai):
            ix=indices[k];forcing=np.maximum(x[ix,1],0)*np.maximum(x[ix,4]-x[ix,3],0)/50*(x[ix,8]-x[ix,2]);v=y[ix]/forcing;fit=curves[j];gradient=fit-v;mu=sum(gradient);lam=mu-np.cumsum(gradient)[:-1];tolerance=1e-6*(1+max(abs(v)))
            assert min(fit)>=-tolerance and min(np.diff(fit))>=-tolerance and mu>=-tolerance and min(lam)>=-tolerance
            assert abs(mu*fit[0])<=tolerance and max(abs(lam*np.diff(fit)))<=tolerance;projection_checks+=1
        query=a['x'][test];zq=(raw(query)-mean)/scale;hq=(raw(query,True)-hm)/hs;hq[:,[9,10]]=np.maximum(-3.,np.minimum(3.,hq[:,[9,10]]));ns=[];os=[];template=[]
        for i,(zz,hh) in enumerate(zip(zq,hq)):
            ix,w=kernel(z,state,zz);ns.append(float(w@labels[ix]));ix,w=kernel(hz,state,hh);os.append(float(w@labels[ix]))
            if len(ai):
                ix,w=kernel(z[ai],state[ai],zz);h=int(query[i,9]/5)-1;forcing=max(query[i,1],0)*max(query[i,4]-query[i,3],0)/50*(query[i,8]-query[i,2]);template.append(float(forcing*(w@curves[ix,h])))
            else:template.append(0.)
        ns=np.array(ns);os=np.array(os);flex=np.zeros(len(query));qb=dose_basis(query)
        for j,h in enumerate((5,10,15,20,25,30)):
            mask=query[:,9]==h;model=m['flexible'][j]
            if model is not None:flex[mask]=(qb[mask]/np.array(model['scale']))@np.array(model['weights'])
        qs=(qb[:,:,None]*(1-np.exp(-query[:,9,None]/np.array([5.,15.,45.]))[:,None,:])).reshape(len(query),15);model=m['monotone'];mono=np.zeros(len(query)) if model is None else (qs/np.array(model['scale']))@np.array(model['weights'])
        for name,value in (('flexible',flex),('global_monotone',mono),('conditional_template',template)):np.testing.assert_allclose(value,out['amplitude_'+name][test],atol=1e-11,rtol=1e-11)
        for name,score,amp in (('matched_baseline',os,flex),('shape_only',os,mono),('gate_only',ns,flex),('joint_global',ns,mono),('primary',ns,template)):predicted[name][test]=np.where(score>=.5,amp,0.)
        prob['new_gate'][test]=ns;prob['old_gate'][test]=os
    for n,p in predicted.items():np.testing.assert_allclose(p,out['prediction_'+n],atol=1e-11,rtol=1e-11)
    for n,p in prob.items():
        np.testing.assert_allclose(p,out['score_'+n],atol=1e-11,rtol=1e-11);cm=dict(tp=0,fn=0,fp=0,tn=0)
        for key in set(ids):
            ix=ids==key;label=max(abs(a['y'][ix]))>1e-4;positive=p[ix][0]>=.5;cm['tp' if label and positive else 'fn' if label else 'fp' if positive else 'tn']+=1
        assert cm==r['confusions'][n]['counts']
    for group,row in r['metrics'].items():
        mask=np.ones(len(ids),bool) if group=='overall' else a[group.split(':')[0]]==group.split(':')[1]
        for name in row['mae']:
            err=abs(out['prediction_'+name]-a['y']);value=np.mean([err[mask&(a['building']==bb)].mean() for bb in set(a['building'][mask])]);assert abs(value-row['mae'][name])<1e-12
    assert r['passed']==all(r['gates'].values())
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),folds=len(models),doses=len(set(ids)),projection_checks=projection_checks,max_nnls_kkt_violation=worst_kkt,checks='All nine whole-building exclusions, input transforms/labels, balanced fitting weights, nonnegative-NNLS optimality, isotonic projection KKT, independent distinct-state kernels and amplitudes/ablations, confusion and all group errors. No test-fold fitting or threshold switching.'))
    print('REHEAT_SHAPE_INDEPENDENT_AUDIT_PASS',len(models),projection_checks,worst_kkt)

if __name__=='__main__':main()

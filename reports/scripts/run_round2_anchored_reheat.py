"""Corrected readout of differenced reheat residuals, retaining the failed parent."""
import argparse
import json
import numpy as np
from run_round2_reheat_increment import inputs,REPO,BASE,CASES,sha,write,verify_plan as verify_parent
from run_round2_thermal_residual import design,read
from round2_thermal_residual import arrival_projection
from round2_reheat_increment import ReheatIncrement,heat_history

OUT=BASE/'anchored_reheat'
ARMS=('background','arrival_only','anchor_only','anchored_heat','guarded_anchored_heat','guarded_anchor_only')
PRIMARY='guarded_anchored_heat'


def corrections(model,heat,stratum):
    active=np.any(heat!=0,axis=-1);ready=(model.count>=48)&(model.excited>=8)
    if model.previous is None:return np.zeros(model.regions),np.zeros(model.regions),ready
    oldx,oldresidual,oldstratum,_=model.previous
    valid=active&ready&np.all(stratum==oldstratum,axis=-1)
    anchor=np.where(valid,oldresidual,0.)
    # The differenced learner predicts a CHANGE, so anchor at the last arrived residual.
    effect=np.einsum('ni,ni->n',model.weights[:,3:],heat-oldx[:,3:])
    return np.where(valid,oldresidual+effect,0.),anchor,ready


def forecast_case(trace,h,s,t,base):
    _,_,_,guard=design(trace,h,s);heat=heat_history(trace['dose'][:881],trace['raw'][:881]);stratum=trace['stratum'][:881];n=t.shape[1]
    model=ReheatIncrement(n);points=[];values=[];readiness=[]
    for k,index in enumerate(h['index']):
        model.observe(t[k],int(index));value,anchor,ready=corrections(model,heat[k],stratum[k])
        projected=arrival_projection(np.stack([base[k],base[k]+value,base[k]+anchor]),h['predictions'][k,3],h['predictions'][k,1],np.full(3,guard[k]))
        row=np.stack([base[k],projected[0],base[k]+anchor,base[k]+value,projected[1],projected[2]])
        if not np.isfinite(row).all() or np.any(row<150) or np.any(row>400):raise ValueError('Anchored prediction diverged')
        points.append(row);values.append(np.stack([value,anchor]));readiness.append(ready)
        model.queue(h['features'][k,:,1:4],heat[k],base[k],stratum[k],np.full(n,not guard[k]),int(index))
    return dict(index=h['index'],prediction=np.asarray(points),correction=np.asarray(values),ready=np.asarray(readiness),arrival_guard=guard,heat_active=np.any(heat!=0,axis=-1),
                weights=model.weights,cov=model.cov,count=model.count,excited=model.excited)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);parent=verify_parent();frozen=dict(parent['inputs'])
    for case in CASES:
        path=BASE/'reheat_increment'/('__'.join(case)+'.npz');frozen[path.relative_to(REPO).as_posix()]=sha(path)
    for name in ('reheat_increment/protocol.json','reheat_increment/verified_review.json'):
        path=BASE/name;frozen[path.relative_to(REPO).as_posix()]=sha(path)
    plan=dict(inputs=frozen,sources={n:sha(REPO/'reports/scripts'/n) for n in ('run_round2_anchored_reheat.py','test_round2_anchored_reheat.py','round2_reheat_increment.py','run_round2_reheat_increment.py')},arms=ARMS,primary=PRIMARY,
        rationale='Explicit post-parent-failure readout correction,not retuned parent. A derivative/residual-difference learner cannot identify absolute residual offset; old heat_level*derivativecoeff readout retained asfailed. Newreadout=r_last_received+heatcoeff*(heat_now-heat_last_received),no nuisanceoffset/output. Samelearner/labels/coefficients/counts/excitationsettings bitwise. Anchoronlycontrol isolates learnedheatresponse fromlast-error persistence. Activeheatcurrent/last2steps andsamepublicstratum required;noheat correctionexactzero. Samearrivalenvelope,all hyperparameters/gates unchanged. Newprimary fixedbeforegeneration/review.',
        gates='Same6strongguardedforecastgates asparent,nowalso include oldfailedincrement primary. Pooledoverall/occupied>=5%betterbestfixedcomparator;eachcaseoverall<=1.01best;eachcaseoccupiedANDunoccupied<=1.05best;arrival864..871pooled<=bestANDeachcase<=1.05best;Denver7unoccupied<=1.01best. Arrivalonly/anchoronly arms diagnostic not posthocreplacement. Fullnopubliclabelleak,stablezeroheatbackgroundidentity,independentreconstruction required.',
        scope='Samefour exposed881prefixes/twobuildings;posthocdesignafterparentfailure. No independent validation,30min/counterfactual actuator/closedloopcomfort/Kaggle improvement or automatic notebook.')
    path=OUT/'protocol.json';plan=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Frozen correction protocol differs')
    if not path.exists():write(path,plan)
    print('ANCHORED_REHEAT_PROTOCOL_LOCKED',sha(path))


def verify_plan():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Source differs')
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Input differs')
    return plan


def generate():
    verify_plan()
    for case in CASES:
        key='__'.join(case);result=forecast_case(*inputs(key));path=OUT/(key+'.npz');np.savez_compressed(path,**result)
        write(path.with_suffix('.json'),dict(arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),status='shadow_recorded',received_updates=880))
    print('FOUR_ANCHORED_REHEAT_SHADOWS_RECORDED')


def independent_review(d,trace,h,s,t,base):
    _,_,_,guard=design(trace,h,s);heat=heat_history(trace['dose'][:881],trace['raw'][:881]);stratum=trace['stratum'][:881];n=t.shape[1]
    x=np.concatenate([h['features'][:,:,1:4],heat],axis=-1);w=np.zeros((n,9));cov=np.tile(np.eye(9)/.1,(n,1,1));count=np.zeros(n,dtype=int);excited=count.copy()
    for k in range(881):
        if k>=2:
            eligible=(not guard[k-1])&(not guard[k-2])&np.all(stratum[k-1]==stratum[k-2],axis=-1)
            dx=x[k-1]-x[k-2];dy=(t[k]-base[k-1])-(t[k-1]-base[k-2])
            for z in np.flatnonzero(eligible):
                px=cov[z]@dx[z];gain=px/(.999+dx[z]@px);w[z]+=gain*(dy[z]-w[z]@dx[z])
                c=(cov[z]-np.outer(gain,px))/.999;cov[z]=(c+c.T)/2;count[z]+=1;excited[z]+=int(np.max(abs(dx[z,3:]))>1e-5)
        ready=(count>=48)&(excited>=8);value=np.zeros(n);anchor=np.zeros(n)
        if k:
            valid=ready&np.any(heat[k]!=0,axis=-1)&np.all(stratum[k]==stratum[k-1],axis=-1)
            # t[k] is the sensor already arrived, labelling origin k-1 only.
            previous=t[k]-base[k-1];effect=np.sum(w[:,3:]*(heat[k]-heat[k-1]),axis=-1)
            value=np.where(valid,previous+effect,0);anchor=np.where(valid,previous,0)
        np.testing.assert_allclose(np.stack([value,anchor]),d['correction'][k],atol=1e-10,rtol=0);np.testing.assert_array_equal(ready,d['ready'][k])
        raw=np.stack([base[k],base[k]+value,base[k]+anchor]);projected=raw.copy()
        if guard[k]:projected=np.minimum(np.maximum(raw,np.minimum(h['predictions'][k,3],h['predictions'][k,1])),np.maximum(h['predictions'][k,3],h['predictions'][k,1]))
        expected=np.stack([base[k],projected[0],raw[2],raw[1],projected[1],projected[2]])
        np.testing.assert_allclose(expected,d['prediction'][k],atol=1e-10,rtol=0)
    np.testing.assert_allclose(w,d['weights'],atol=1e-10,rtol=1e-10);np.testing.assert_allclose(cov,d['cov'],atol=1e-9,rtol=1e-10)
    np.testing.assert_array_equal(count,d['count']);np.testing.assert_array_equal(excited,d['excited'])


def review():
    plan=verify_plan();pool={};cases=[];archives={}
    for case in CASES:
        key='__'.join(case);trace,h,s,t,base=inputs(key);d=read('anchored_reheat',key);old=read('reheat_increment',key);p=read('online_reheat',key);schedule=read('schedule_forcing',key)
        path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Output hash differs')
        archives[key]=sha(path)
        for name in ('weights','cov','count','excited'):np.testing.assert_array_equal(d[name],old[name+'_0'])
        independent_review(d,trace,h,s,t,base)
        if not np.array_equal(schedule['targets'],p['targets'][:881]) or not np.array_equal(t[1:],p['targets'][:880]):raise ValueError('Received target clock differs')
        mask=(~d['arrival_guard'])[:,None]&~d['heat_active'];np.testing.assert_array_equal(d['prediction'][:,4][mask],base[mask])
        target=p['targets'][:881];ix=d['index'];prior=read('history_signal',key);mix=read('signal_experts',key);hybrid=read('hybrid_forecast',key);thermal=read('thermal_residual',key)
        points={name:d['prediction'][:,j] for j,name in enumerate(ARMS)}
        points.update(history_mode=h['predictions'][:,3],mode_curve=h['predictions'][:,1],history_only=h['predictions'][:,2],aligned=h['predictions'][:,0],trend=p['predictions'][:881,1],persistence=t,
            linear_reheat=p['predictions'][:881,3],old_bank=p['predictions'][:881,4],old_mixture=mix['prediction'][:881],fixed_hybrid=hybrid['hybrid'][:881],previous_history_signal=prior['prediction'],
            history_unclipped=base,previous_thermal=thermal['prediction'][:,3],previous_increment=old['prediction'][:,3])
        scores={}
        for group,sel in dict(overall=ix>=288,occupied=(ix>=288)&schedule['occupied'],unoccupied=(ix>=288)&~schedule['occupied'],arrival=(ix>=864)&(ix<=871),stable=(ix>=288)&~d['arrival_guard']).items():
            scores[group]={}
            for name,value in points.items():
                error=abs(value-target)[sel].reshape(-1);scores[group][name]=dict(mae=float(error.mean()),n=int(error.size));pool.setdefault(group,{}).setdefault(name,[]).append(error)
        cases.append(dict(case=key,scores=scores,stable_zero_heat_identity_points=int(mask[ix>=288].sum()),active_ready_points=int((d['heat_active'][ix>=288]&d['ready'][ix>=288]).sum())))
    summary={g:{name:dict(mae=float(np.concatenate(a).mean()),n=sum(len(v) for v in a)) for name,a in row.items()} for g,row in pool.items()}
    def best(row):return min(v['mae'] for name,v in row.items() if name not in ARMS)
    gates=dict(pooled_overall=summary['overall'][PRIMARY]['mae']<=.95*best(summary['overall']),pooled_occupied=summary['occupied'][PRIMARY]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][PRIMARY]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        each_case_occupied_and_unoccupied=all(c['scores'][g][PRIMARY]['mae']<=1.05*best(c['scores'][g]) for c in cases for g in ('occupied','unoccupied')),
        arrival=summary['arrival'][PRIMARY]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][PRIMARY]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        denver7_unoccupied=cases[3]['scores']['unoccupied'][PRIMARY]['mae']<=1.01*best(cases[3]['scores']['unoccupied']))
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),archives=archives,scores=summary,cases=cases,gates=gates,primary=PRIMARY,
        current_state_screen_pass=all(gates.values()),checks=dict(parent_RLS_state_bitwise_identical=True,independent_readout_RLS_reconstruction=True,prediction_absolute_tolerance_K=1e-10,zero_heat_stable_background_identity_exact=True,delayed_public_label_alignment=True),scope=plan['scope']))
    print(json.dumps(dict(gates=gates,scores=summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','generate','review'));globals()[parser.parse_args().command]()

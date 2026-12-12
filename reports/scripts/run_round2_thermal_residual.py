"""Locked joint thermal-background/reheat residual screen on exact public traces."""
import argparse
import json
import numpy as np
from run_round2_history_signal import REPO,BASE,CASES,check_plan,sha,write
from round2_thermal_residual import ThermalResidual,arrival_projection

OUT=BASE/'thermal_residual'
ARMS=('pooled_background','pooled_thermal','partitioned_background','partitioned_thermal','partitioned_thermal_unprotected')
PRIMARY='partitioned_thermal'


def read(folder,key):
    with np.load(BASE/folder/(key+'.npz'),allow_pickle=False) as a:return {n:a[n] for n in a.files}


def design(trace,history,schedule):
    ix=history['index'];n=history['features'].shape[1]
    if not np.array_equal(trace['index'][:881],ix):raise ValueError('Trace support differs')
    dose=trace['dose'][:881,:,0,:]
    change=np.zeros((881,n));change[1:]=np.diff(dose[:,:,3],axis=0)
    u=np.concatenate([dose,change[...,None]],axis=-1)
    regime=(2*trace['stratum'][:881,:,0]+trace['stratum'][:881,:,1]).astype(int)
    guard=np.zeros(881,dtype=bool)
    for clock in ('mode','age_mode'):
        for k in np.flatnonzero(np.diff(schedule[clock]))+1:guard[k:min(k+7,881)]=True
    return history['features'],u,regime,guard


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);check_plan();inputs={}
    if json.loads((BASE/'thermal_inputs/status.json').read_text())['status']!='complete_verified':raise ValueError('Public input replays incomplete')
    for case in CASES:
        key='__'.join(case)
        for folder in ('thermal_inputs','online_reheat','history_background','history_signal','signal_experts','hybrid_forecast','schedule_forcing','loss_head_factorial'):
            path=BASE/folder/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Unverified archive')
            inputs[path.relative_to(REPO).as_posix()]=sha(path)
    for name in ('thermal_inputs/protocol.json','loss_head_factorial/verified_review.json','loss_background/verified_review.json'):
        path=BASE/name;inputs[path.relative_to(REPO).as_posix()]=sha(path)
    plan=dict(cases=CASES,steps=882,arms=ARMS,primary=PRIMARY,
        sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_thermal_residual.py','test_round2_thermal_residual.py','run_round2_thermal_residual.py')},inputs=inputs,
        model='Joint additive ridgeRLS of frozen-origin error of corrected-linear forecast,NOTmixtureweights. Background features inherited [bias,trend,fastgap,slowgap];onepooledblock vs4blocks(publicagedcomfort x previousfan). Responsefeatures sharedjointly:alignedair/outside/occupancy/correctedwaterdose pluschangeofwaterdose. No privateKv/dischargecap/reward/mass/branchlabel. Residual coefficients signed,notidentifiedphysicalgains. Ridge10,forget.999,zero,min48labelsperregime;fallbackverifiedhistory_mode. Resetperepisode. Labels onlynextreceivedsensor minusFROZENoriginlinearforecast. Exclude training origins first7aftercurrentORagedpublicmodechange. No hyperparametersearch,teacherretuning orthermalparameterfit.',
        protection='All4factorial arms projected at unionfirst7current/agedmode origins to public envelope of unchanged history_mode andmode_curve; extraunprotected primaryhead armdiagnoses guard. Envelope is reference constraint,NOTcomfort/safe-transfer guarantee; no target used. Guard/timing sameallcases,notDenver-specific.',
        gates='Same6primarygates,strongfixedcomparators include history_mode,mode_curve,history_only,aligned,trend,persistence,linear_reheat,old_bank,old_mixture,fixed_hybrid,previous_history_signal,history_unclipped. Pooledoverall/occupied>=5%betterbest;eachcaseoverall<=1.01best;eachcaseoccupiedANDunoccupied<=1.05best;arrival864..871pooled<=bestANDeachcase<=1.05best;Denver7unoccupied<=1.01best. Allstratareported;extraarmsnoteligibleforposthocprimaryreplacement. Oldfailedgates unchanged.',
        scope='Four exposedcommon881prefixes/twobuildings,thermalinputs exact1152stepV12read-only replays. Newcurrent-stateprediction screen,not30min/counterfactualresponse/closedloopcomfort/Kagglequalification. No controller/notebook export.')
    path=OUT/'protocol.json';plan=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Frozen screen differs')
    if not path.exists():write(path,plan)
    print('THERMAL_RESIDUAL_PROTOCOL_LOCKED',sha(path),'primary',PRIMARY)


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
        key='__'.join(case);trace=read('thermal_inputs',key)
        # Do not load archived evaluation targets or learner label arrays here.
        with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:h={n:a[n] for n in ('index','predictions','features')}
        with np.load(BASE/'schedule_forcing'/(key+'.npz'),allow_pickle=False) as a:s={n:a[n] for n in ('mode','age_mode')}
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:p=a['predictions'][:881]
        b,u,regime,guard=design(trace,h,s);n=p.shape[-1]
        models=[ThermalResidual(n,partitioned=j>=2,response=bool(j%2)) for j in range(4)]
        values=[];ready_rows=[]
        for k,index in enumerate(h['index']):
            candidates=[];ready=[]
            for model in models:
                model.observe(p[k,0],int(index))
                v,r=model.predict(b[k],u[k],regime[k],p[k,3],h['predictions'][k,3])
                model.queue(b[k],u[k],regime[k],p[k,3],np.full(n,not guard[k]),int(index))
                candidates.append(v);ready.append(r)
            raw=np.asarray(candidates)
            protected=arrival_projection(raw,h['predictions'][k,3],h['predictions'][k,1],np.full(4,guard[k]))
            values.append(np.concatenate([protected,raw[3:4]],axis=0));ready_rows.append(ready)
        path=OUT/(key+'.npz');data=dict(index=h['index'],prediction=values,ready=ready_rows,arrival_guard=guard)
        for j,model in enumerate(models):data.update({f'weights_{j}':model.weights,f'cov_{j}':model.cov,f'count_{j}':model.count})
        np.savez_compressed(path,**data)
        write(path.with_suffix('.json'),dict(arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),status='shadow_recorded',received_updates=880))
    print('THERMAL_RESIDUAL_FOUR_CASES_RECORDED')


def independent_reconstruction(d,trace,h,s,p):
    b,u,regime,guard=design(trace,h,s);n=p.shape[-1];all_values=[]
    for arm in range(4):
        dim=(16 if arm>=2 else 4)+(5 if arm%2 else 0);w=np.zeros((n,dim));cov=np.tile(np.eye(dim)/10,(n,1,1));count=np.zeros((n,4),dtype=int)
        previous=None;values=[];ready=[]
        for k,index in enumerate(h['index']):
            if previous is not None and not guard[k-1]:
                x,oldregime=previous;px=np.einsum('nij,nj->ni',cov,x);gain=px/(.999+np.einsum('ni,ni->n',x,px))[:,None]
                error=p[k,0]-p[k-1,3]-np.einsum('ni,ni->n',w,x)
                w+=gain*error[:,None];c=(cov-np.einsum('ni,nj->nij',gain,px))/.999;cov=(c+c.transpose(0,2,1))/2
                count[np.arange(n),oldregime if arm>=2 else 0]+=1
            x=np.zeros((n,dim))
            if arm>=2:
                for z in range(n):x[z,4*regime[k,z]:4*regime[k,z]+4]=b[k,z]
            else:x[:,:4]=b[k]
            if arm%2:x[:,-5:]=u[k]
            valid=count[np.arange(n),regime[k] if arm>=2 else np.zeros(n,dtype=int)]>=48
            values.append(np.where(valid,p[k,3]+np.einsum('ni,ni->n',w,x),h['predictions'][k,3]));ready.append(valid)
            previous=(x.copy(),regime[k].copy())
        for name,a in (('weights',w),('cov',cov),('count',count)):
            np.testing.assert_array_equal(a,d[f'{name}_{arm}'])
        np.testing.assert_array_equal(np.asarray(ready),d['ready'][:,arm]);all_values.append(values)
    raw=np.asarray(all_values).transpose(1,0,2);protected=raw.copy()
    for k in range(881):
        if guard[k]:protected[k]=np.minimum(np.maximum(raw[k],np.minimum(h['predictions'][k,3],h['predictions'][k,1])),np.maximum(h['predictions'][k,3],h['predictions'][k,1]))
    np.testing.assert_array_equal(np.concatenate([protected,raw[:,3:4]],axis=1),d['prediction'])


def review():
    plan=verify_plan();cases=[];pool={};archives={}
    for case in CASES:
        key='__'.join(case);d=read('thermal_residual',key);p=read('online_reheat',key);trace=read('thermal_inputs',key)
        h=read('history_background',key);s=read('schedule_forcing',key);old=read('history_signal',key);mix=read('signal_experts',key);hybrid=read('hybrid_forecast',key);factor=read('loss_head_factorial',key)
        path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Shadow archive differs')
        archives[key]=sha(path)
        if not np.array_equal(trace['temperature'][:881],p['predictions'][:881,0]) or not np.array_equal(s['targets'],p['targets'][:881]) or not np.array_equal(p['predictions'][1:881,0],p['targets'][:880]):raise ValueError('Public timing/targets differ')
        independent_reconstruction(d,trace,h,s,p['predictions'][:881])
        if not np.isfinite(d['prediction']).all():raise ValueError('Nonfinite shadow')
        target=p['targets'][:881];ix=d['index'];points={name:d['prediction'][:,j] for j,name in enumerate(ARMS)}
        points.update(history_mode=h['predictions'][:,3],mode_curve=h['predictions'][:,1],history_only=h['predictions'][:,2],aligned=h['predictions'][:,0],
            trend=p['predictions'][:881,1],persistence=p['predictions'][:881,0],linear_reheat=p['predictions'][:881,3],old_bank=p['predictions'][:881,4],
            old_mixture=mix['prediction'][:881],fixed_hybrid=hybrid['hybrid'][:881],previous_history_signal=old['prediction'],history_unclipped=factor['prediction'][:,1])
        _,_,_,guard=design(trace,h,s)
        masks=dict(overall=ix>=288,occupied=(ix>=288)&s['occupied'],unoccupied=(ix>=288)&~s['occupied'],arrival=(ix>=864)&(ix<=871),mode_guard=(ix>=288)&guard,stable=(ix>=288)&~guard)
        scores={}
        for group,mask in masks.items():
            scores[group]={}
            for name,value in points.items():
                errors=abs(value-target)[mask].reshape(-1);scores[group][name]=dict(mae=float(errors.mean()),n=int(errors.size));pool.setdefault(group,{}).setdefault(name,[]).append(errors)
        heat=(trace['raw'][:881,:,0]>1e-8)&(trace['raw'][:881,:,1]>0)&(trace['raw'][:881,:,3]>trace['raw'][:881,:,2])
        hm=(ix>=288)[:,None]&~s['occupied'][:,None]&heat
        heat_scores={name:float(abs(value-target)[hm].mean()) if hm.any() else None for name,value in points.items()}
        cases.append(dict(case=key,scores=scores,unoccupied_reheat_proxy_points=int(hm.sum()),unoccupied_reheat_proxy_mae=heat_scores,ready_fraction_after_burnin=d['ready'][ix>=288].mean(axis=(0,2)).tolist()))
    summary={g:{name:dict(mae=float(np.concatenate(a).mean()),n=sum(len(v) for v in a)) for name,a in row.items()} for g,row in pool.items()}
    def best(row):return min(v['mae'] for name,v in row.items() if name not in ARMS)
    gates=dict(pooled_overall=summary['overall'][PRIMARY]['mae']<=.95*best(summary['overall']),pooled_occupied=summary['occupied'][PRIMARY]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][PRIMARY]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        each_case_occupied_and_unoccupied=all(c['scores'][g][PRIMARY]['mae']<=1.05*best(c['scores'][g]) for c in cases for g in ('occupied','unoccupied')),
        arrival=summary['arrival'][PRIMARY]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][PRIMARY]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        denver7_unoccupied=cases[3]['scores']['unoccupied'][PRIMARY]['mae']<=1.01*best(cases[3]['scores']['unoccupied']))
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),archives=archives,
        scores=summary,cases=cases,gates=gates,primary=PRIMARY,current_state_screen_pass=all(gates.values()),
        checks=dict(frozen_input_hashes=True,public_delayed_labels=True,full_RLS_and_predictions_bitwise_reconstructed=True,origin_teacher_frozen=True,reference_envelope_exact=True,finite=True),scope=plan['scope']))
    print(json.dumps(dict(gates=gates,scores=summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','generate','review'));globals()[parser.parse_args().command]()

"""Preserved-background reheat increment with separately measured arrival guard."""
import argparse
import json
import numpy as np
from run_round2_history_signal import REPO,BASE,CASES,check_plan,sha,write
from run_round2_thermal_residual import design,read as parent_read
from round2_thermal_residual import arrival_projection
from round2_reheat_increment import ReheatIncrement,heat_history

OUT=BASE/'reheat_increment'
ARMS=('background','arrival_only','increment_only','guarded_increment','guarded_level')
PRIMARY='guarded_increment'


def inputs(key):
    trace=parent_read('thermal_inputs',key)
    with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:h={n:a[n] for n in ('index','features','predictions')}
    with np.load(BASE/'schedule_forcing'/(key+'.npz'),allow_pickle=False) as a:s={n:a[n] for n in ('mode','age_mode')}
    with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:temperature=a['predictions'][:881,0]
    with np.load(BASE/'loss_head_factorial'/(key+'.npz'),allow_pickle=False) as a:background=a['prediction'][:,1]
    return trace,h,s,temperature,background


def forecast_case(trace,h,s,temperature,background):
    _,_,_,guard=design(trace,h,s);heat=heat_history(trace['dose'][:881],trace['raw'][:881])
    nuisance=h['features'][:,:,1:4];stratum=trace['stratum'][:881];n=temperature.shape[1]
    models=[ReheatIncrement(n,differenced=True),ReheatIncrement(n,differenced=False)]
    predictions=[];corrections=[];readiness=[]
    for k,index in enumerate(h['index']):
        row=[];ready=[]
        for model in models:
            model.observe(temperature[k],int(index));correction,r,_=model.predict(heat[k]);row.append(correction);ready.append(r)
            model.queue(nuisance[k],heat[k],background[k],stratum[k],np.full(n,not guard[k]),int(index))
        base=background[k];delta,level=row
        unguarded=base+delta
        projected=arrival_projection(np.stack([base,unguarded,base+level]),h['predictions'][k,3],h['predictions'][k,1],np.full(3,guard[k]))
        points=np.stack([base,projected[0],unguarded,projected[1],projected[2]])
        if not np.isfinite(points).all() or np.any(points<150) or np.any(points>400):raise ValueError('Forecast diverged without temperature clipping')
        predictions.append(points);corrections.append(row);readiness.append(ready)
    result=dict(index=h['index'],prediction=np.asarray(predictions),correction=np.asarray(corrections),ready=np.asarray(readiness),arrival_guard=guard,heat_active=np.any(heat!=0,axis=-1))
    for j,model in enumerate(models):result.update({f'weights_{j}':model.weights,f'cov_{j}':model.cov,f'count_{j}':model.count,f'excited_{j}':model.excited})
    return result


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);check_plan();frozen={}
    for case in CASES:
        key='__'.join(case)
        for folder in ('thermal_inputs','history_background','schedule_forcing','online_reheat','loss_head_factorial','history_signal','signal_experts','hybrid_forecast','thermal_residual'):
            path=BASE/folder/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Archived input differs')
            frozen[path.relative_to(REPO).as_posix()]=sha(path)
    for folder in ('thermal_residual','loss_head_factorial'):
        path=BASE/folder/'verified_review.json';frozen[path.relative_to(REPO).as_posix()]=sha(path)
    source_names=('round2_reheat_increment.py','test_round2_reheat_increment.py','run_round2_reheat_increment.py','test_round2_reheat_increment_integration.py','run_round2_thermal_residual.py','round2_thermal_residual.py')
    plan=dict(cases=CASES,arms=ARMS,primary=PRIMARY,inputs=frozen,sources={n:sha(REPO/'reports/scripts'/n) for n in source_names},
        model='Frozen background=previous history_unclipped readout. Never refit it. Add6publicheatfeatures:current correctedwaterdose andairside q*(water-SAT)/50 withvalve>0,plusone/twostep lags. Threeinheritedtrend/fastgap/slowgap nuisancefeatures partialoutcorrelatedbackground. PrimaryRLS uses adjacent-difference of residual(nextreceivedT-FROZENoriginbackground),dx nuisances+heat,onlypairswithsamepublicagedcomfort/fan/headcount andoutsideunionfirst7current/agedmodeguard. Ridge.1/forget.999,min48eligible+8heatdosechanges>1e-5 inheritedfromgainlearner;zero/resetepisode. OutputONLY6heatcoefficients timescurrent/lagheatfeatures,notnuisanceprediction. Zeroheatcurrentandlast2steps givesexactzerocorrection. Signedcoefficients predictiveresidual,NOTidentified physicalKv/capacity.',
        arms_design='Background unchanged;arrivalenvelopeonly;incrementonly;fixedPRIMARYguarded_increment;guarded_leveldiagnostic uses levelresidualregression withotherwiseidentical data/support. Publichistory_mode/mode_curve referenceenvelope samepreviousprotocol. Mainprimary andallcomparators fixedbeforegeneration;no selecting bestarmafterresults. Changesareforecastonly,notV12commands. Generatornotloadevaluationtargets/labelarrays.',
        gates='Same6primarygates,comparatorsincludehistory_mode,mode_curve,history_only,aligned,trend,persistence,linear_reheat,old_bank,old_mixture,fixed_hybrid,previous_history_signal,history_unclipped,previous_thermal. Pooledoverall/occupied>=5%betterbest;eachcaseoverall<=1.01best;eachcaseoccupiedANDunoccupied<=1.05best;arrival864..871pooled<=bestANDeachcase<=1.05best;Denver7unoccupied<=1.01best. Structural stable-zeroheat background identity andindependentcausalRLSreconstruction required. Preserveearlierfailures;arrival_only notretrospectiveprimary.',
        scope='Four exposed shared881prefixes/twobuildings. No new simulation or parametersweep. Forecast improvement not30minresponse/comfort/Kaggleorcontroller/notebook qualification.')
    path=OUT/'protocol.json';plan=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Frozen design differs')
    if not path.exists():write(path,plan)
    print('REHEAT_INCREMENT_PROTOCOL_LOCKED',sha(path),'primary',PRIMARY)


def verify_plan():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Frozen source differs')
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Frozen input differs')
    return plan


def generate():
    verify_plan()
    for case in CASES:
        key='__'.join(case);result=forecast_case(*inputs(key));path=OUT/(key+'.npz')
        np.savez_compressed(path,**result);write(path.with_suffix('.json'),dict(arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),status='shadow_recorded',received_updates=880))
    print('REHEAT_INCREMENT_FOUR_SHADOWS_RECORDED')


def reconstruct(d,trace,h,s,temperature,background):
    heat=heat_history(trace['dose'][:881],trace['raw'][:881]);guard=d['arrival_guard'];stratum=trace['stratum'][:881];n=temperature.shape[1];records=[];allready=[]
    for arm in range(2):
        w=np.zeros((n,9));cov=np.tile(np.eye(9)/.1,(n,1,1));count=np.zeros(n,dtype=int);excited=count.copy();prior=None;pending=None;values=[];ready=[]
        for k in range(881):
            if pending is not None:
                origin,z=pending;residual=temperature[k]-background[origin]
                if prior is not None:
                    oldorigin,oldz,oldresidual=prior;dx=z-oldz;dy=residual-oldresidual
                    eligible=(not guard[origin])&(not guard[oldorigin])&np.all(stratum[origin]==stratum[oldorigin],axis=-1)
                    for region in np.flatnonzero(eligible):
                        x=dx[region] if arm==0 else z[region];y=dy[region] if arm==0 else residual[region]
                        # Independent scalar-region recurrence; small FP differences allowed.
                        px=cov[region]@x;gain=px/(.999+x@px)
                        w[region]+=gain*(y-w[region]@x)
                        c=(cov[region]-np.outer(gain,px))/.999;cov[region]=(c+c.T)/2
                        count[region]+=1;excited[region]+=int(np.max(abs(dx[region,3:]))>1e-5)
                prior=(origin,z.copy(),residual.copy())
            valid=(count>=48)&(excited>=8);active=np.any(heat[k]!=0,axis=-1)
            values.append(np.where(valid&active,np.sum(w[:,3:]*heat[k],axis=-1),0.));ready.append(valid)
            pending=(k,np.concatenate([h['features'][k,:,1:4],heat[k]],axis=-1))
        np.testing.assert_allclose(w,d[f'weights_{arm}'],atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(cov,d[f'cov_{arm}'],atol=1e-9,rtol=1e-10)
        np.testing.assert_array_equal(count,d[f'count_{arm}']);np.testing.assert_array_equal(excited,d[f'excited_{arm}']);np.testing.assert_array_equal(ready,d['ready'][:,arm])
        records.append(values)
    correction=np.asarray(records).transpose(1,0,2)
    np.testing.assert_allclose(correction,d['correction'],atol=1e-10,rtol=0)
    raw=np.stack([background,background+correction[:,0],background+correction[:,1]],axis=1);expected=raw.copy()
    for k in range(881):
        if guard[k]:expected[k]=np.minimum(np.maximum(raw[k],np.minimum(h['predictions'][k,3],h['predictions'][k,1])),np.maximum(h['predictions'][k,3],h['predictions'][k,1]))
    expected=np.stack([background,expected[:,0],raw[:,1],expected[:,1],expected[:,2]],axis=1)
    np.testing.assert_allclose(expected,d['prediction'],atol=1e-10,rtol=0)


def review():
    plan=verify_plan();pool={};cases=[];archives={}
    for case in CASES:
        key='__'.join(case);trace,h,s,t,base=inputs(key);d=parent_read('reheat_increment',key);p=parent_read('online_reheat',key);schedule=parent_read('schedule_forcing',key)
        path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Output differs')
        archives[key]=sha(path)
        if not np.array_equal(p['predictions'][1:881,0],p['targets'][:880]) or not np.array_equal(schedule['targets'],p['targets'][:881]):raise ValueError('Target clock differs')
        reconstruct(d,trace,h,s,t,base)
        stable_zero=(~d['arrival_guard'])[:,None]&~d['heat_active']
        np.testing.assert_array_equal(d['prediction'][:,3][stable_zero],base[stable_zero]);np.testing.assert_array_equal(d['prediction'][:,2][~d['heat_active']],base[~d['heat_active']])
        target=p['targets'][:881];ix=d['index'];previous=parent_read('history_signal',key);old=parent_read('signal_experts',key);hybrid=parent_read('hybrid_forecast',key);thermal=parent_read('thermal_residual',key)
        points={name:d['prediction'][:,j] for j,name in enumerate(ARMS)}
        points.update(history_mode=h['predictions'][:,3],mode_curve=h['predictions'][:,1],history_only=h['predictions'][:,2],aligned=h['predictions'][:,0],
            trend=p['predictions'][:881,1],persistence=t,linear_reheat=p['predictions'][:881,3],old_bank=p['predictions'][:881,4],
            old_mixture=old['prediction'][:881],fixed_hybrid=hybrid['hybrid'][:881],previous_history_signal=previous['prediction'],history_unclipped=base,previous_thermal=thermal['prediction'][:,3])
        masks=dict(overall=ix>=288,occupied=(ix>=288)&schedule['occupied'],unoccupied=(ix>=288)&~schedule['occupied'],arrival=(ix>=864)&(ix<=871),stable=(ix>=288)&~d['arrival_guard'])
        scores={}
        for group,mask in masks.items():
            scores[group]={}
            for name,value in points.items():
                error=abs(value-target)[mask].reshape(-1);scores[group][name]=dict(mae=float(error.mean()),n=int(error.size));pool.setdefault(group,{}).setdefault(name,[]).append(error)
        heat=(trace['raw'][:881,:,0]>0)&(trace['raw'][:881,:,1]>0)&(trace['raw'][:881,:,3]>trace['raw'][:881,:,2]);hm=(ix>=288)[:,None]&~schedule['occupied'][:,None]&heat
        cases.append(dict(case=key,scores=scores,heat_active_points=int(d['heat_active'][ix>=288].sum()),ready_active_points=int((d['heat_active'][ix>=288]&d['ready'][ix>=288,0]).sum()),
            changed_points=int((d['prediction'][:,3][ix>=288]!=base[ix>=288]).sum()),zero_heat_stable_identity_points=int(stable_zero[ix>=288].sum()),
            unoccupied_heat_proxy_mae={name:float(abs(value-target)[hm].mean()) if hm.any() else None for name,value in points.items()}))
    summary={g:{name:dict(mae=float(np.concatenate(a).mean()),n=sum(len(v) for v in a)) for name,a in row.items()} for g,row in pool.items()}
    def best(row):return min(v['mae'] for name,v in row.items() if name not in ARMS)
    gates=dict(pooled_overall=summary['overall'][PRIMARY]['mae']<=.95*best(summary['overall']),pooled_occupied=summary['occupied'][PRIMARY]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][PRIMARY]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        each_case_occupied_and_unoccupied=all(c['scores'][g][PRIMARY]['mae']<=1.05*best(c['scores'][g]) for c in cases for g in ('occupied','unoccupied')),
        arrival=summary['arrival'][PRIMARY]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][PRIMARY]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        denver7_unoccupied=cases[3]['scores']['unoccupied'][PRIMARY]['mae']<=1.01*best(cases[3]['scores']['unoccupied']))
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),archives=archives,
        scores=summary,cases=cases,gates=gates,primary=PRIMARY,current_state_screen_pass=all(gates.values()),
        checks=dict(independent_RLS_predictions=True,absolute_prediction_tolerance_K=1e-10,delayed_target_clock=True,zero_heat_stable_background_identity_exact=True,frozen_background_unchanged=True),scope=plan['scope']))
    print(json.dumps(dict(scores=summary,gates=gates),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','generate','review'));globals()[parser.parse_args().command]()

"""Fixed 2x2 shadow: history/mode head by clipped/unclipped prequential loss."""
import argparse
import json
import numpy as np
from run_round2_history_signal import REPO,BASE,CASES,check_plan,sha,write

OUT=BASE/'loss_head_factorial'
ARMS=('history_clipped','history_unclipped','mode_clipped','mode_unclipped')
PRIMARY='mode_unclipped'


class Readout:
    def __init__(self,regions,clipped):
        self.loss=np.zeros((regions,3));self.scale=np.full(regions,.01)
        self.clipped=clipped;self.pending=None;self.received=None;self.samples=0

    def receive(self,temperature,index):
        t=np.asarray(temperature,dtype=float)
        if t.shape!=self.scale.shape or not np.isfinite(t).all():raise ValueError('Invalid public sensor')
        if self.received is not None and index!=self.received+1:raise ValueError('Skipped public label')
        if self.pending is not None:
            origin,components=self.pending
            if index!=origin+1:raise ValueError('Wrong delayed label')
            error=abs(components-t[:,None]);z=error/np.maximum(self.scale[:,None],.01)
            self.loss=.99*self.loss+.01*(np.minimum(z,10) if self.clipped else z)
            self.scale=.99*self.scale+.01*error[:,0];self.samples+=1;self.pending=None
        self.received=index

    def issue(self,components,index):
        p=np.asarray(components,dtype=float)
        if p.shape!=self.loss.shape or not np.isfinite(p).all():raise ValueError('Invalid component')
        if self.received!=index or self.pending is not None:raise ValueError('Label not consumed')
        if self.samples<48:
            w=np.zeros_like(p);w[:,0]=1;value=p[:,0].copy()
        else:
            logits=-(self.loss-self.loss.min(axis=-1,keepdims=True))/.25
            w=np.exp(np.maximum(logits,-700));w/=w.sum(axis=-1,keepdims=True)
            value=p[:,0]+np.sum(w*(p-p[:,0:1]),axis=-1)
        self.pending=(index,p.copy());return value,w


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);check_plan();inputs={}
    for case in CASES:
        for folder in ('online_reheat','history_background','history_signal','signal_experts','hybrid_forecast','schedule_forcing'):
            path=BASE/folder/('__'.join(case)+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Parent archive differs')
            inputs[path.relative_to(REPO).as_posix()]=sha(path)
    for name in ('loss_background/verified_review.json','loss_background/protocol.json','history_signal/verified_review.json'):
        path=BASE/name;inputs[path.relative_to(REPO).as_posix()]=sha(path)
    plan=dict(inputs=inputs,sources={n:sha(REPO/'reports/scripts'/n) for n in ('run_round2_loss_head_factorial.py','test_round2_loss_head_factorial.py')},
        arms=ARMS,primary=PRIMARY,
        design='Fixed2x2,no tuning: head history_mode vs previously verified mode_only; normalized prequential .99loss clipped10 vs unclipped. Prior-scale .01floor/head0 update,temp.25,min48headfallback unchanged. No change to history/mode head learning or inherited gain. Reset eachcase. Primary mode_unclipped fixed before scoring; other3arms diagnostic,notfallback winners. Current public sensor only labels previous queued origin. No targets read during generation.',
        gates='Same six current-state guards: pooledoverall andoccupied>=5%better bestfixed comparator; eachcaseoverall<=1.01best; everycaseoccupied ANDunoccupied<=1.05best; arrival864..871pooled<=best andeachcase<=1.05best; Denver7unoccupied<=1.01best. Fixedcomparators history_mode,mode_curve,history_only,aligned,trend,persistence,linear_reheat,old_bank,old_mixture,fixed_hybrid,previous_history_signal. Oldfailedgates unchanged. No perpointoracle or selectingprimaryfromfour.',
        scope='Post-diagnosis shared881/fourexposedcases/twobuildings shadow,not independent/30min/actuator/comfort/Kaggle evidence. No controller or notebook automatic export.')
    path=OUT/'protocol.json';plan=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Locked protocol differs')
    if not path.exists():write(path,plan)
    print('LOSS_HEAD_FACTORIAL_LOCKED',sha(path),'primary',PRIMARY)


def verify_plan():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Frozen input differs')
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Frozen source differs')
    return plan


def generate():
    verify_plan()
    for case in CASES:
        key='__'.join(case)
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:p=a['predictions'][:881];ix=a['index'][:881]
        with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:h=a['predictions']
        models=[Readout(p.shape[-1],clipped=j%2==0) for j in range(4)];values=[];weights=[]
        for k,i in enumerate(ix):
            row=[];ws=[]
            for j,m in enumerate(models):
                m.receive(p[k,0],int(i))
                components=np.stack([h[k,3 if j<2 else 1],p[k,1],p[k,0]],axis=-1)
                v,w=m.issue(components,int(i));row.append(v);ws.append(w)
            values.append(row);weights.append(ws)
        path=OUT/(key+'.npz');np.savez_compressed(path,index=ix,prediction=values,weights=weights)
        write(path.with_suffix('.json'),dict(arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),updates=880))
    print('FACTORIAL_FOUR_CASES_RECORDED')


def review():
    plan=verify_plan();pool={};cases=[];archives={}
    for case in CASES:
        key='__'.join(case)
        def read(folder):
            with np.load(BASE/folder/(key+'.npz'),allow_pickle=False) as a:return {n:a[n] for n in a.files}
        d=read('loss_head_factorial');p=read('online_reheat');h=read('history_background');s=read('schedule_forcing');old=read('history_signal');prior=read('signal_experts');hybrid=read('hybrid_forecast')
        path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Output differs')
        archives[key]=sha(path);ix=d['index'];target=p['targets'][:881]
        if not np.array_equal(ix,np.arange(1,882)) or not np.array_equal(target,s['targets']) or not np.array_equal(p['predictions'][1:881,0],target[:-1]):raise ValueError('Clock or target differs')
        if not np.array_equal(d['prediction'][:,0],old['prediction']) or not np.array_equal(d['weights'][:,0],old['weights']):raise ValueError('Legacy arm is not exact')
        for j in range(4):
            components=np.stack([h['predictions'][:,3 if j<2 else 1],p['predictions'][:881,1],p['predictions'][:881,0]],axis=-1)
            if not np.array_equal(d['prediction'][:48,j],components[:48,:,0]):raise ValueError('Fallback differs')
            loss=np.zeros_like(components[0]);scale=np.full(components.shape[1],.01)
            for k in range(881):
                if k:
                    error=abs(components[k-1]-target[k-1,:,None]);z=error/np.maximum(scale[:,None],.01)
                    loss=.99*loss+.01*(np.minimum(z,10) if j%2==0 else z)
                    scale=.99*scale+.01*error[:,0]
                logits=-(loss-loss.min(axis=-1,keepdims=True))/.25
                expected=np.exp(np.maximum(logits,-700));expected/=expected.sum(axis=-1,keepdims=True)
                if k<48:expected[:]=0;expected[:,0]=1
                np.testing.assert_allclose(d['weights'][k,j],expected,atol=1e-14,rtol=0)
            np.testing.assert_allclose(d['weights'][:,j].sum(axis=-1),1,atol=1e-12,rtol=0)
            np.testing.assert_allclose((d['weights'][:,j]*components).sum(axis=-1),d['prediction'][:,j],atol=1e-10,rtol=0)
        if not np.isfinite(d['prediction']).all():raise ValueError('Nonfinite prediction')
        points={name:d['prediction'][:,j] for j,name in enumerate(ARMS)}
        points.update(history_mode=h['predictions'][:,3],mode_curve=h['predictions'][:,1],history_only=h['predictions'][:,2],aligned=h['predictions'][:,0],
            trend=p['predictions'][:881,1],persistence=p['predictions'][:881,0],linear_reheat=p['predictions'][:881,3],old_bank=p['predictions'][:881,4],
            old_mixture=prior['prediction'][:881],fixed_hybrid=hybrid['hybrid'][:881],previous_history_signal=old['prediction'])
        scores={}
        for group,mask in dict(overall=ix>=288,occupied=(ix>=288)&s['occupied'],unoccupied=(ix>=288)&~s['occupied'],arrival=(ix>=864)&(ix<=871)).items():
            scores[group]={}
            for name,value in points.items():
                err=abs(value-target)[mask].reshape(-1);scores[group][name]=dict(mae=float(err.mean()),n=int(err.size))
                pool.setdefault(group,{}).setdefault(name,[]).append(err)
        cases.append(dict(case=key,scores=scores))
    summary={g:{n:dict(mae=float(np.concatenate(a).mean()),n=sum(len(v) for v in a)) for n,a in row.items()} for g,row in pool.items()}
    def best(row):return min(value['mae'] for name,value in row.items() if name not in ARMS)
    gates=dict(pooled_overall=summary['overall'][PRIMARY]['mae']<=.95*best(summary['overall']),
        pooled_occupied=summary['occupied'][PRIMARY]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][PRIMARY]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        each_case_occupied_and_unoccupied=all(c['scores'][g][PRIMARY]['mae']<=1.05*best(c['scores'][g]) for c in cases for g in ('occupied','unoccupied')),
        arrival=summary['arrival'][PRIMARY]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][PRIMARY]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        denver7_unoccupied=cases[3]['scores']['unoccupied'][PRIMARY]['mae']<=1.01*best(cases[3]['scores']['unoccupied']))
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),archives=archives,
        scores=summary,cases=cases,gates=gates,primary=PRIMARY,current_state_screen_pass=all(gates.values()),
        checks=dict(legacy_arm_exact=True,independent_delayed_scores=True,shared_clock_and_labels=True,history_mode_fallback_exact=True,finite_convex_weights=True),scope=plan['scope']))
    print(json.dumps(dict(gates=gates,scores=summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','generate','review'));globals()[parser.parse_args().command]()

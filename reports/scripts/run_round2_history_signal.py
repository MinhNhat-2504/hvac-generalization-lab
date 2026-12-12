"""Locked history/trend/persistence shadow on shared archived support only."""
import argparse
import json
import numpy as np
from analyze_round2_signal_experts import REPO, BASE, CASES, sha, write
from round2_signal_experts import SignalExperts

OUT=BASE/'history_signal'


def blend(history, public_predictions, index):
    n=history.shape[1];model=SignalExperts(n);pred=[];weights=[];samples=[]
    for k,i in enumerate(index):
        # Current persistence sensor labels ONLY the previous queued forecast.
        model.observe(public_predictions[k,0],int(i))
        components=np.stack([history[k],public_predictions[k,1],public_predictions[k,0]],axis=1)
        value,w=model.predict(components)
        pred.append(value);weights.append(w);samples.append(model.samples)
        model.queue(components,int(i))
    return dict(index=index,prediction=np.asarray(pred),weights=np.asarray(weights),samples=np.asarray(samples))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs={}
    for case in CASES:
        key='__'.join(case)
        for folder in ('online_reheat','history_background','signal_experts','schedule_forcing','hybrid_forecast'):
            path=BASE/folder/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Archived input hash differs')
            inputs[path.relative_to(REPO).as_posix()]=sha(path)
    for folder in ('history_background','signal_experts','signal_diagnosis'):
        path=BASE/folder/'verified_review.json'
        if json.loads(path.read_text())['status']!='complete_verified':raise ValueError('Parent not verified')
        inputs[path.relative_to(REPO).as_posix()]=sha(path)
    source_names=('round2_signal_experts.py','run_round2_history_signal.py','test_round2_history_signal.py')
    protocol=dict(cases=CASES,origins=[1,881],burnin=288,inputs=inputs,
        sources={n:sha(REPO/'reports/scripts'/n) for n in source_names},
        design='One fixed substitution: history_mode replaces old-bank; retain received trend and persistence, exact inherited SignalExperts EWMA .99, prior-scale floor .01K, loss clip10, temperature .25, minimum48labels. No new regime switching/parameter search/gain fitting. Episode reset. Generator reads only saved component predictions and current public received temperature, not targets. Previous queued origin alone learns at next arrival.',
        gates='All six required: pooled overall>=5%better best comparator; pooled occupied>=5%better best; each-case overall<=1.01best; every-case occupied AND unoccupied<=1.05best; pooled arrival864..871<=best AND eachcase<=1.05best; Denver7 unoccupied<=1.01best. Comparators fixed: history_mode, mode_curve, history_only, aligned, trend, persistence, correctedlinear, oldbank, oldmixture, fixedhybrid. No retrospective winner perpoint. Every stratum reported. Prior failed gates preserved.',
        scope='Post-diagnosis design on four exposed prefixes/two buildings, common881frames only; not new independent confirmation/30min/actuator/comfort/Kaggle or notebook qualification.')
    path=OUT/'protocol.json';expected=json.loads(json.dumps(protocol))
    if path.exists() and json.loads(path.read_text())!=expected:raise ValueError('Locked protocol differs')
    if not path.exists():write(path,expected)
    print('HISTORY_SIGNAL_PROTOCOL_LOCKED',sha(path))


def check_plan():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Frozen source differs')
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Frozen input differs')
    return plan


def generate():
    check_plan()
    for case in CASES:
        key='__'.join(case)
        with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:
            history=a['predictions'][:,3];ix=a['index']
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:
            public=a['predictions'][:881];online_ix=a['index'][:881]
        if not np.array_equal(ix,np.arange(1,882)) or not np.array_equal(ix,online_ix):raise ValueError('Component clocks differ')
        result=blend(history,public,ix)
        path=OUT/(key+'.npz');np.savez_compressed(path,**result)
        write(path.with_suffix('.json'),dict(arrays_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'),updates=880))
    print('FOUR_HISTORY_SIGNAL_SHADOWS_RECORDED')


def review():
    check_plan();pooled={};cases=[];archive_hashes={}
    for case in CASES:
        key='__'.join(case);path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Readout record differs')
        archive_hashes[key]=sha(path)
        with np.load(path,allow_pickle=False) as a:d={k:a[k] for k in a.files}
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:
            p=a['predictions'][:881];target=a['targets'][:881];occupied=a['occupied'][:881];ix=a['index'][:881]
        with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:h=a['predictions']
        with np.load(BASE/'schedule_forcing'/(key+'.npz'),allow_pickle=False) as a:
            if not np.array_equal(a['targets'],target):raise ValueError('Historical target differs')
        with np.load(BASE/'signal_experts'/(key+'.npz'),allow_pickle=False) as a:oldmix=a['prediction'][:881]
        with np.load(BASE/'hybrid_forecast'/(key+'.npz'),allow_pickle=False) as a:hybrid=a['hybrid'][:881]
        if not np.array_equal(p[1:,0],target[:-1]):raise ValueError('Next received label differs')
        if not np.array_equal(d['samples'],np.arange(881)) or not np.array_equal(d['index'],ix):raise ValueError('Coverage differs')
        w=d['weights']
        if not np.isfinite(d['prediction']).all() or np.any(w<0) or np.max(abs(w.sum(axis=-1)-1))>1e-12:raise ValueError('Invalid mixture')
        if not np.array_equal(d['prediction'][:48],h[:48,3]):raise ValueError('History fallback differs')
        components=np.stack([h[:,3],p[:,1],p[:,0]],axis=-1)
        if np.max(abs((components*w).sum(axis=-1)-d['prediction']))>1e-10:raise ValueError('Convex mixture differs')
        # Independently reconstruct delayed scores using evaluation labels only
        # AFTER the previous decision, including the original scale update order.
        loss=np.zeros((p.shape[2],3));scale=np.full(p.shape[2],.01)
        for k in range(881):
            if k:
                error=abs(components[k-1]-target[k-1,:,None])
                loss=.99*loss+.01*np.minimum(error/np.maximum(scale[:,None],.01),10)
                scale=.99*scale+.01*error[:,0]
            expected=np.zeros_like(loss);expected[:,0]=1
            if k>=48:
                logits=-(loss-loss.min(axis=-1,keepdims=True))/.25
                expected=np.exp(np.maximum(logits,-700));expected/=expected.sum(axis=-1,keepdims=True)
            np.testing.assert_allclose(w[k],expected,atol=1e-14,rtol=0)
        forecasts=dict(history_signal=d['prediction'],history_mode=h[:,3],mode_curve=h[:,1],history_only=h[:,2],aligned=h[:,0],
            trend=p[:,1],persistence=p[:,0],linear_reheat=p[:,3],old_bank=p[:,4],old_mixture=oldmix,fixed_hybrid=hybrid)
        scores={}
        for group,mask in dict(overall=ix>=288,occupied=(ix>=288)&occupied,unoccupied=(ix>=288)&~occupied,arrival=(ix>=864)&(ix<=871)).items():
            scores[group]={}
            if not mask.any():raise ValueError('Empty predefined stratum')
            for name,value in forecasts.items():
                error=abs(value-target)[mask].reshape(-1)
                scores[group][name]=dict(mae=float(error.mean()),n=int(error.size))
                pooled.setdefault(group,{}).setdefault(name,[]).append(error)
        cases.append(dict(case=key,scores=scores,mean_weights=w[ix>=288].mean(axis=(0,1)).tolist()))
    summary={g:{n:dict(mae=float(np.concatenate(es).mean()),n=sum(len(e) for e in es)) for n,es in rows.items()} for g,rows in pooled.items()}
    name='history_signal'
    def best(row):return min(v['mae'] for k,v in row.items() if k!=name)
    gates=dict(pooled_overall=summary['overall'][name]['mae']<=.95*best(summary['overall']),
        pooled_occupied=summary['occupied'][name]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][name]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        each_case_occupied_and_unoccupied=all(c['scores'][g][name]['mae']<=1.05*best(c['scores'][g]) for c in cases for g in ('occupied','unoccupied')),
        arrival=summary['arrival'][name]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][name]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        denver7_unoccupied=cases[3]['scores']['unoccupied'][name]['mae']<=1.01*best(cases[3]['scores']['unoccupied']))
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),
        archives=archive_hashes,scores=summary,cases=cases,gates=gates,current_state_screen_pass=all(gates.values()),
        checks=dict(delayed_weight_reconstruction=True,received_label_parity=True,shared_target_parity=True,history_warmup_parity=True,normalized_convex_weights=True),
        scope='881 shared exposed frames only; no new simulator/controller/30min/comfort/Kaggle qualification; previous failed gates retained.'))
    print(json.dumps(dict(scores=summary,gates=gates),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','generate','review'))
    globals()[parser.parse_args().command]()

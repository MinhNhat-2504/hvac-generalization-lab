"""Fixed four-case scoring with old hybrid/mode/history comparisons."""
import json
import numpy as np
from analyze_round2_signal_experts import REPO,BASE,OUT,CASES,sha,write


def metric(x):
    x=np.asarray(x);return dict(n=int(x.size),mae=float(np.mean(abs(x))),max_abs_K=float(np.max(abs(x))))


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    for n,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Signal expert source differs')
    for path,digest in plan['inputs'].items():
        if sha(REPO/path)!=digest:raise ValueError('Archived signal input differs')
    for n,digest in plan['reviewed_methods'].items():
        if sha(REPO/'reports'/n)!=digest:raise ValueError('Prior-method review differs')
    pooled={};shared={};cases=[];inputs={};weight_totals=[]
    names=('persistence','trend','old_bank','linear_reheat','fixed_hybrid','signal_mixture')
    for case in CASES:
        key='__'.join(case);path=OUT/(key+'.npz');meta=json.loads(path.with_suffix('.json').read_text());inputs[key]=sha(path.with_suffix('.json'))
        if meta['arrays_sha256']!=sha(path) or meta['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Readout record differs')
        with np.load(path,allow_pickle=False) as a:d={k:a[k] for k in a.files}
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:p={k:a[k] for k in ('index','predictions','targets','occupied')}
        with np.load(BASE/'hybrid_forecast'/(key+'.npz'),allow_pickle=False) as a:hybrid=a['hybrid'][:1151]
        with np.load(BASE/'room_dynamics'/(key+'.npz'),allow_pickle=False) as a:
            if not np.array_equal(a['targets'][:1151],p['targets']):raise ValueError('Historical hybrid targets differ')
        with np.load(BASE/'history_background'/(key+'.npz'),allow_pickle=False) as a:history=a['predictions']
        with np.load(BASE/'schedule_forcing'/(key+'.npz'),allow_pickle=False) as a:
            if not np.array_equal(a['targets'],p['targets'][:881]):raise ValueError('Historical mode/history targets differ')
        ix=d['index'];target=p['targets'];w=d['weights'];pred=d['prediction']
        if not np.array_equal(ix,np.arange(1,1152)) or not np.array_equal(p['index'],ix) or not np.isfinite(pred).all():raise ValueError('Forecast coverage differs')
        if not np.array_equal(p['predictions'][1:,0],target[:-1]):raise ValueError('Arrived public label differs from previous evaluation target')
        if not np.array_equal(d['samples'],np.arange(1151)) or meta['updates']!=1150:raise ValueError('Causal label count differs')
        if np.any(w<0) or np.max(abs(w.sum(axis=2)-1))>1e-12:raise ValueError('Invalid signal weights')
        warm=d['samples']<48
        if not np.array_equal(pred[warm],p['predictions'][warm,4]):raise ValueError('Warmup fallback differs')
        forecasts=np.stack([p['predictions'][:,0],p['predictions'][:,1],p['predictions'][:,4],p['predictions'][:,3],hybrid,pred],axis=1)
        errors=forecasts-target[:,None,:]
        masks=dict(overall=ix>=288,occupied=(ix>=288)&p['occupied'],arrival=(ix>=864)&(ix<=871),temporal_extension=ix>=882)
        scores={}
        for label,mask in masks.items():
            scores[label]={}
            for j,name in enumerate(names):
                e=errors[:,j][mask].reshape(-1);scores[label][name]=metric(e);pooled.setdefault(label,{}).setdefault(name,[]).append(e)
        shared_scores={}
        for label,mask in (('overall',ix[:881]>=288),('occupied',(ix[:881]>=288)&p['occupied'][:881])):
            row={name:forecasts[:881,j] for j,name in enumerate(names)}
            row.update(mode_curve=history[:,1],history_mode=history[:,3]);shared_scores[label]={}
            for name,point in row.items():
                e=(point-target[:881])[mask].reshape(-1);shared_scores[label][name]=metric(e);shared.setdefault(label,{}).setdefault(name,[]).append(e)
        weight_totals.append(w[ix>=288].reshape(-1,3));cases.append(dict(case=key,scores=scores,shared881=shared_scores))
    summary={label:{name:metric(np.concatenate(e)) for name,e in rows.items()} for label,rows in pooled.items()}
    short={label:{name:metric(np.concatenate(e)) for name,e in rows.items()} for label,rows in shared.items()}
    candidate='signal_mixture';baselines=names[:-1]
    def best(row):return min(row[name]['mae'] for name in row if name!=candidate)
    gates=dict(pooled_overall=summary['overall'][candidate]['mae']<=.95*best(summary['overall']),
        pooled_occupied=summary['occupied'][candidate]['mae']<=.95*best(summary['occupied']),
        each_case_overall=all(c['scores']['overall'][candidate]['mae']<=1.01*best(c['scores']['overall']) for c in cases),
        arrival=summary['arrival'][candidate]['mae']<=best(summary['arrival']) and all(c['scores']['arrival'][candidate]['mae']<=1.05*best(c['scores']['arrival']) for c in cases),
        each_case_occupied=all(c['scores']['occupied'][candidate]['mae']<=1.05*best(c['scores']['occupied']) for c in cases),
        shared_prior_guard=all(short[label][candidate]['mae']<=1.01*best(short[label]) for label in ('overall','occupied')))
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        scores=summary,shared881=short,cases=cases,gates=gates,current_state_screen_pass=all(gates.values()),
        mean_weights_after_burnin=np.mean(np.concatenate(weight_totals),axis=0).tolist(),
        checks=dict(full_finite_coverage=True,received_label_timing_exact=True,normalized_weights=True,warmup_fallback_exact=True),
        scope='Four exposed prefixes/two buildings,current-stateonly. Fixedadaptive signalreadout,notnewtemperaturegain,physicalthreshold or30min/actuator/comfort/control/notebookqualification. Old failed gates retained.')
    write(OUT/'verified_review.json',review);print(json.dumps(dict(scores=summary,shared881=short,gates=gates),indent=2))


if __name__=='__main__':main()

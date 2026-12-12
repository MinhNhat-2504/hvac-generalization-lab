"""Exposed offline diagnostic of archived pre-decision weights, not a new readout."""
import argparse
import json
import math
import numpy as np
from run_round2_history_signal import REPO, BASE, CASES, check_plan, sha, write

OUT=BASE/'weight_lag'
NAMES=('history_mode','trend','persistence')


def error_parts(components,weights,target):
    residual=components-target[...,None];errors=abs(residual)
    weighted=(weights*errors).sum(axis=-1)
    mixture=abs((weights*residual).sum(axis=-1));oracle=errors.min(axis=-1)
    gap=weighted-oracle;cancellation=weighted-mixture
    if np.min(gap)<-1e-12 or np.min(cancellation)<-1e-12:
        raise ValueError('Invalid convex-error decomposition')
    np.testing.assert_allclose(mixture-oracle,gap-cancellation,atol=1e-12,rtol=0)
    return errors,mixture,oracle,gap,cancellation


def adaptation(weights,errors,start,width=7):
    """Posthoc fixed-window winner; no claimed deployable oracle or causal delay."""
    before=errors[start-width:start].mean(axis=0);after=errors[start:start+width].mean(axis=0)
    old=before.argmin(axis=-1);new=after.argmin(axis=-1)
    # Only numerical ties excluded, no minimum effect-size selection.
    valid=(np.sort(before,axis=-1)[:,1]-before.min(axis=-1)>1e-12)&(np.sort(after,axis=-1)[:,1]-after.min(axis=-1)>1e-12)
    changed=valid&(old!=new);top=weights[start:start+width].argmax(axis=-1)
    match=top==new[None,:];first=np.where(match.any(axis=0),match.argmax(axis=0),width)
    return dict(changed_unique_winner=int(changed.sum()),
        onset_matching=int((changed&match[0]).sum()),
        first_top_match_counts=[int((changed&(first==i)).sum()) for i in range(width)],
        no_top_match_within_window=int((changed&(first==width)).sum()))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);check_plan();inputs={}
    for case in CASES:
        for folder in ('history_signal','online_reheat','history_background','schedule_forcing'):
            path=BASE/folder/('__'.join(case)+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Parent archive differs')
            inputs[path.relative_to(REPO).as_posix()]=sha(path)
    for name in ('history_signal/protocol.json','history_signal/verified_review.json'):
        path=BASE/name;inputs[path.relative_to(REPO).as_posix()]=sha(path)
    plan=dict(inputs=inputs,sources={n:sha(REPO/'reports/scripts'/n) for n in ('analyze_round2_weight_lag.py','test_round2_weight_lag.py')},
        scope='Posthoc exposed diagnostic only; no new model, simulation, gate, controller or notebook.',
        definitions='Primary clock=current public comfort-mode switch, aged interval clock separately reported (+one frame in archive). All events at origins>=288 with full -7..+12 support. Fixed first7post-switch vs previous7 mean-error unique winner perregion; report changed winners, initial rank and firsttopmatch age0..6, unmatched right-censored at7. Hindsight winners/convex hull are diagnostics, never deployment decisions. Groups overall/occupied/unoccupied/eachclock on/off age0..6 and stable; allcase andpooled, no event exclusion. Independent exact score/scale/weight reconstruction from only previous arrived labels; analytic .99 half-life not an observed adaptation time. Decompose weighted error-minerror minus cancellation=mixtureerror-minerror; perpoint oracle is optimistic descriptive bound.')
    path=OUT/'protocol.json';value=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Diagnostic lock differs')
    if not path.exists():write(path,value)
    print('WEIGHT_LAG_DIAGNOSTIC_LOCKED',sha(path))


def run():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Input differs')
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Source differs')
    cases=[];pooled={};events=[]
    for case in CASES:
        key='__'.join(case)
        def load(folder):
            with np.load(BASE/folder/(key+'.npz'),allow_pickle=False) as a:return {n:a[n] for n in a.files}
        d=load('history_signal');p=load('online_reheat');h=load('history_background');s=load('schedule_forcing')
        ix=d['index'];target=p['targets'][:881];w=d['weights']
        if not np.array_equal(target,s['targets']) or not np.array_equal(p['predictions'][1:881,0],target[:-1]):raise ValueError('Label alignment differs')
        components=np.stack([h['predictions'][:,3],p['predictions'][:881,1],p['predictions'][:881,0]],axis=-1)
        loss=np.zeros_like(w[0]);scale=np.full(w.shape[1],.01);losses=[];scales=[];clipped=[]
        for k in range(len(ix)):
            if k:
                err=abs(components[k-1]-target[k-1,:,None]);normalized=err/np.maximum(scale[:,None],.01)
                loss=.99*loss+.01*np.minimum(normalized,10);scale=.99*scale+.01*err[:,0]
            losses.append(loss.copy());scales.append(scale.copy())
            logits=-(loss-loss.min(axis=-1,keepdims=True))/.25
            expected=np.exp(np.maximum(logits,-700));expected/=expected.sum(axis=-1,keepdims=True)
            if k<48:expected[:]=0;expected[:,0]=1
            np.testing.assert_allclose(w[k],expected,atol=1e-14,rtol=0)
            # Diagnostic only: this target is not fed into the current weights.
            clipped.append(abs(components[k]-target[k,:,None])/np.maximum(scale[:,None],.01)>10)
        errors,mix,oracle,gap,cancel=error_parts(components,w,target)
        np.testing.assert_allclose(mix,abs(d['prediction']-target),atol=1e-12,rtol=0)
        winner=errors.argmin(axis=-1);top=w.argmax(axis=-1);r=components-target[...,None]
        same=(np.all(r>=0,axis=-1)|np.all(r<=0,axis=-1))
        # The target being outside the convex hull identifies a component limitation.
        hull_distance=np.maximum(np.maximum(components.min(axis=-1)-target,target-components.max(axis=-1)),0)
        mode_error=abs(h['predictions'][:,1]-target)
        records={};masks=dict(overall=ix>=288,occupied=(ix>=288)&s['occupied'],unoccupied=(ix>=288)&~s['occupied'])
        for clock in ('mode','age_mode'):
            mode=s[clock];age=np.full(881,9999);direction=np.full(881,-1)
            changes=np.flatnonzero(np.diff(mode))+1
            for start in changes:
                stop=next((j for j in changes if j>start),881)
                age[start:stop]=np.arange(stop-start);direction[start:stop]=mode[start]
                if ix[start]>=288 and start>=7 and start+13<=881:
                    event=dict(case=key,clock=clock,origin=int(ix[start]),direction='on' if mode[start] else 'off',
                        adaptation=adaptation(w,errors,int(start)),curve=[])
                    for offset in range(-6,13):
                        j=start+offset
                        event['curve'].append(dict(offset=offset,mae=errors[j].mean(axis=0).tolist(),
                            mixture_mae=float(mix[j].mean()),mean_weights=w[j].mean(axis=0).tolist(),
                            top_mismatch=float((top[j]!=winner[j]).mean())))
                    events.append(event)
            masks[clock+'_on']=(ix>=288)&(age<7)&(direction==1)
            masks[clock+'_off']=(ix>=288)&(age<7)&(direction==0)
            masks[clock+'_stable']=(ix>=288)&(age>=7)
        for group,mask in masks.items():
            arrays=dict(component_mae=errors[mask],mixture_mae=mix[mask],hindsight_min_mae=oracle[mask],
                weighted_selection_gap=gap[mask],cancellation_gain=cancel[mask],
                top_mismatch=(top!=winner)[mask],same_signed_components=same[mask],
                convex_hull_distance=hull_distance[mask],mode_curve_mae=mode_error[mask],
                mean_weights=w[mask],clipped_loss_fraction=np.asarray(clipped)[mask])
            records[group]={n:(float(a.mean()) if a.ndim==2 else a.mean(axis=(0,1)).tolist()) for n,a in arrays.items()}
            records[group]['points']=int(mix[mask].size)
            for name,a in arrays.items():pooled.setdefault(group,{}).setdefault(name,[]).append(a.reshape((-1,3)) if a.ndim==3 else a.reshape(-1))
        cases.append(dict(case=key,groups=records))
        np.savez_compressed(OUT/(key+'.npz'),index=ix,predecision_loss=losses,predecision_scale=scales)
    summary={g:{n:(np.concatenate(a).mean(axis=0).tolist() if np.concatenate(a).ndim==2 else float(np.concatenate(a).mean())) for n,a in rows.items()} for g,rows in pooled.items()}
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),
        sources_and_inputs_verified=True,predecision_weights_exact=True,absolute_error_decomposition_exact=True,
        ewma_half_life_steps=math.log(.5)/math.log(.99),ewma_half_life_minutes=5*math.log(.5)/math.log(.99),
        component_order=NAMES,groups=summary,cases=cases,events=events,
        scope=plan['scope'],caution='Hindsight winner/firstmatch does not establish causal lag or achievable gain; correlated exposed points, both clocks overlap, no independent evidence or retuning.'))
    print('WEIGHT_LAG_DIAGNOSIS_COMPLETE_VERIFIED',len(events),'clock-specific event records')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run'));globals()[p.parse_args().command]()

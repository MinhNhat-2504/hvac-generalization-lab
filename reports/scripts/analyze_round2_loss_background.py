"""Complete raw/normalized/clipped loss and history-background diagnostic batch."""
import argparse
import json
import numpy as np
from run_round2_history_signal import REPO,BASE,CASES,check_plan,sha,write

OUT=BASE/'loss_background'


def score_states(errors):
    raw=np.zeros_like(errors[0]);norm=raw.copy();clip=raw.copy();scale=np.full(raw.shape[0],.01)
    records=[]
    for k in range(len(errors)):
        if k:
            e=errors[k-1];z=e/np.maximum(scale[:,None],.01)
            raw=.99*raw+.01*e;norm=.99*norm+.01*z;clip=.99*clip+.01*np.minimum(z,10)
            scale=.99*scale+.01*e[:,0]
        records.append(np.stack([raw,norm,clip]))
    return np.asarray(records)


def correction_parts(baseline,target,terms):
    delta=terms.sum(axis=-1);new=baseline+delta
    difference=abs(new-target)-abs(baseline-target)
    secant=np.divide(difference,delta,out=np.zeros_like(delta),where=abs(delta)>1e-12)
    parts=secant[...,None]*terms
    np.testing.assert_allclose(parts.sum(axis=-1),difference,atol=1e-10,rtol=0)
    return parts


def history_terms(h):
    n=h['features'].shape[1];w=np.zeros((n,4));cov=np.tile(np.eye(4)/10,(n,1,1));count=0;out=[]
    labels={}
    for j,index in enumerate(h['label_index']):
        if h['label_h'][j]==1:labels.setdefault(int(index),[]).append(j)
    for k,index in enumerate(h['index']):
        for j in labels.get(int(index),[]):
            if index-h['label_origin'][j]!=1:raise ValueError('Unavailable history label')
            x=h['label_x'][j];y=h['label_y'][j];px=np.einsum('nij,nj->ni',cov,x)
            gain=px/(.999+np.einsum('ni,ni->n',x,px))[:,None]
            w+=gain*(y-np.einsum('ni,ni->n',w,x))[:,None]
            c=(cov-np.einsum('ni,nj->nij',gain,px))/.999;cov=(c+c.transpose(0,2,1))/2;count+=1
        out.append(h['features'][k]*w if count>=48 else np.zeros_like(w))
    result=np.asarray(out)
    np.testing.assert_allclose(result.sum(axis=-1),h['predictions'][:,2]-h['predictions'][:,0],atol=1e-10,rtol=0)
    return result


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);check_plan();inputs={}
    for case in CASES:
        for folder in ('history_signal','online_reheat','history_background','schedule_forcing'):
            path=BASE/folder/('__'.join(case)+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
            if sha(path)!=meta['arrays_sha256']:raise ValueError('Parent archive differs')
            inputs[path.relative_to(REPO).as_posix()]=sha(path)
    for name in ('weight_lag/verified_review.json','history_signal/verified_review.json','reheat_input_trace/public_trace.npz','reheat_input_trace/recorder_review.json'):
        path=BASE/name;inputs[path.relative_to(REPO).as_posix()]=sha(path)
    plan=dict(inputs=inputs,sources={n:sha(REPO/'reports/scripts'/n) for n in ('analyze_round2_loss_background.py','test_round2_loss_background.py')},
        scope='One complete posthoc diagnosis batch. No new forecasts/controllers or selection gates, no simulation or tuning; four exposed shared881 prefixes only.',
        design='Decompose same .99 predecision score into raw abs-error EWMA, common previous-scale-normalized EWMA, normalized clipped10 EWMA. Rank disagreements and realized component errors evaluated descriptively; not issued forecasts or a validated selector. Scale update order unchanged. Reconstruct horizon1 history RLS from arrived stable-label archives; split signed corrections intercept/trend/fastgap/slowgap/event. Secant absolute-error contribution exact, not causal ablation. Allcases/all-occupied-unoccupied and currentmode on/off first7/stable, all39Denverrooms, fixed144blocks, alignedpreviousfan/reheatinputproxy. No private temperature/mass/physicalheat input, oracle gate or head retuning.')
    path=OUT/'protocol.json';plan=json.loads(json.dumps(plan))
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Diagnostic protocol differs')
    if not path.exists():write(path,plan)
    print('LOSS_BACKGROUND_DIAGNOSTIC_LOCKED',sha(path))


def run():
    plan=json.loads((OUT/'protocol.json').read_text())
    for name,digest in plan['inputs'].items():
        if sha(REPO/name)!=digest:raise ValueError('Input differs')
    for name,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Source differs')
    cases=[];pool={};artifacts={}
    for case in CASES:
        key='__'.join(case)
        def read(folder):
            with np.load(BASE/folder/(key+'.npz'),allow_pickle=False) as a:return {n:a[n] for n in a.files}
        h=read('history_background');p=read('online_reheat');s=read('schedule_forcing');d=read('history_signal')
        ix=h['index'];target=p['targets'][:881];hp=h['predictions'];components=np.stack([hp[:,3],p['predictions'][:881,1],p['predictions'][:881,0]],axis=-1)
        if not np.array_equal(s['targets'],target) or not np.array_equal(p['predictions'][1:881,0],target[:-1]):raise ValueError('Labels differ')
        errors=abs(components-target[...,None]);states=score_states(errors)
        logits=-(states[:,2]-states[:,2].min(axis=-1,keepdims=True))/.25
        weights=np.exp(np.maximum(logits,-700));weights/=weights.sum(axis=-1,keepdims=True)
        weights[:48]=0;weights[:48,:,0]=1
        np.testing.assert_allclose(weights,d['weights'],atol=1e-14,rtol=0)
        top=states.argmin(axis=-1);sorted_states=np.sort(states,axis=-1);unique=(sorted_states[:,:,:,1]-sorted_states[:,:,:,0])>1e-12
        selected=np.stack([np.take_along_axis(errors,top[:,j,:,None],axis=-1)[...,0] for j in range(3)],axis=-1)
        terms=history_terms(h);event=hp[:,3]-hp[:,2];allterms=np.concatenate([terms,event[...,None]],axis=-1)
        parts=correction_parts(hp[:,0],target,allterms)
        residual=hp[:,3]-target;needed=target-hp[:,0];correction=hp[:,3]-hp[:,0]
        names=('aligned','history_only','history_mode','mode_curve','linear_reheat','mixture')
        forecasts=np.stack([hp[:,0],hp[:,2],hp[:,3],hp[:,1],p['predictions'][:881,3],d['prediction']],axis=-1)
        signed=forecasts-target[...,None]
        age=np.full(881,9999);direction=np.full(881,-1);last=None
        for k in range(1,881):
            if s['mode'][k]!=s['mode'][k-1]:last=k
            if last is not None:age[k]=k-last;direction[k]=s['mode'][last]
        full=np.broadcast_to((ix>=288)[:,None],target.shape)
        masks=dict(overall=full,occupied=full&s['occupied'][:,None],unoccupied=full&~s['occupied'][:,None],
            mode_on=full&((age<7)&(direction==1))[:,None],mode_off=full&((age<7)&(direction==0))[:,None],stable=full&(age>=7)[:,None])
        if case==('building_train_1','denver_7'):
            with np.load(BASE/'reheat_input_trace/public_trace.npz',allow_pickle=False) as a:
                if not np.array_equal(a['index'][:881],ix) or not np.array_equal(a['temperature'][:881],p['predictions'][:881,0]):raise ValueError('Aligned input trace differs')
                fan=a['stratum'][:881,:,1]>0;q=a['raw'][:881,:,0];valve=a['raw'][:881,:,1];sat=a['raw'][:881,:,2];water=a['raw'][:881,:,3]
            heat=(q>1e-8)&(valve>0)&(water>sat)
            for f in (0,1):
                for v in (0,1):masks[f'unoccupied_fan{f}_heatproxy{v}']=masks['unoccupied']&(fan==f)&(heat==v)
            for start in range(288,882,144):masks[f'unoccupied_origins_{start}_{min(start+143,881)}']=masks['unoccupied']&((ix>=start)&(ix<start+144))[:,None]
            for room in range(target.shape[1]):masks[f'unoccupied_region_{room}']=masks['unoccupied']&(np.arange(target.shape[1])==room)[None,:]
        rows={}
        for group,mask in masks.items():
            if not mask.any():continue
            # Common unique-score support avoids treating numerical ties as flips.
            norm_valid=mask&unique[:,0]&unique[:,1];clip_valid=mask&unique[:,1]&unique[:,2]
            row=dict(points=int(mask.sum()),mae=dict(zip(names,abs(signed)[mask].mean(axis=0).tolist())),
                bias=dict(zip(names,signed[mask].mean(axis=0).tolist())),
                abs_error_contributions=parts[mask].mean(axis=0).tolist(),
                signed_correction_terms=allterms[mask].mean(axis=0).tolist(),
                history_correction_wrong_direction=float((correction[mask]*needed[mask]<0).mean()),
                normalized_flip_rate=float((top[:,0][norm_valid]!=top[:,1][norm_valid]).mean()) if norm_valid.any() else None,
                clipped_flip_rate=float((top[:,1][clip_valid]!=top[:,2][clip_valid]).mean()) if clip_valid.any() else None,
                raw_norm_clip_selected_component_mae=selected[mask].mean(axis=0).tolist(),
                normalization_selected_error_delta=float((selected[:,:,1]-selected[:,:,0])[mask].mean()),
                clipping_selected_error_delta=float((selected[:,:,2]-selected[:,:,1])[mask].mean()),
                predecision_top_shares=[np.bincount(top[:,j][mask],minlength=3).astype(float).tolist() for j in range(3)])
            row['predecision_top_shares']=(np.array(row['predecision_top_shares'])/mask.sum()).tolist();rows[group]=row
            if group in ('overall','occupied','unoccupied','mode_on','mode_off','stable'):
                pool.setdefault(group,[]).append(row)
        cases.append(dict(case=key,groups=rows))
        path=OUT/(key+'.npz');np.savez_compressed(path,index=ix,predecision_scores=states,history_terms=terms)
        artifacts[path.name]=sha(path)
    pooled={}
    for group,rows in pool.items():
        n=sum(r['points'] for r in rows)
        pooled[group]=dict(points=n,
            raw_norm_clip_selected_component_mae=(sum(r['points']*np.asarray(r['raw_norm_clip_selected_component_mae']) for r in rows)/n).tolist(),
            normalization_selected_error_delta=sum(r['points']*r['normalization_selected_error_delta'] for r in rows)/n,
            clipping_selected_error_delta=sum(r['points']*r['clipping_selected_error_delta'] for r in rows)/n,
            mae={name:sum(r['points']*r['mae'][name] for r in rows)/n for name in rows[0]['mae']})
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),artifacts=artifacts,
        checks=dict(predecision_scores_exact=True,history_RLS_terms_exact=True,correction_error_closure=True,public_target_and_trace_alignment=True),
        component_order=['history_mode','trend','persistence'],correction_order=['intercept','trend','fast_gap','slow_gap','event'],
        groups=pooled,cases=cases,scope=plan['scope'],limitations='Rank-only retrospective comparison on fixed prediction traces; no alternative forecast issued or validated. Secant terms are correlated algebraic contributions, not independent mechanisms. Global zero headcount and positive input reheat proxy are not per-room occupancy or measured heat.'))
    print('LOSS_BACKGROUND_BATCH_COMPLETE_VERIFIED')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));globals()[parser.parse_args().command]()

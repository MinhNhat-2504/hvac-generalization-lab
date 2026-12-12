"""Post-hoc support and additive-logit diagnosis; never refits frozen models."""
import argparse
import json
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_response_gate import OUT as PARENT,TRAIN,REPO,sha,write,verify_plan
from round2_response_gate import features

OUT=PARENT.parent/'response_gate_support_20261204'
NAMES=('temperature','airflow_proxy','reference_valve','SAT_proxy','water','pressure','headcount','comfort_mode','candidate_valve','trend_5min','trend_30min','signed_delta','absolute_delta','min_valve','max_valve','airflow_x_water_minus_SAT','airflow_x_reference','airflow_x_candidate')
RAW_INDICES=(0,1,2,3,4,5,6,7,8,10,11)

def outside(z,train):
    lo=train.min(0);hi=train.max(0)
    return np.maximum(lo-z,0)+np.maximum(z-hi,0)

def state_nearest(train,query,states):
    """Keep one best dose per distinct training checkpoint; no labels used."""
    distance=np.sqrt(np.mean((train-query)**2,axis=1));result=[]
    for state in sorted(set(states)):
        ix=np.flatnonzero(states==state);best=ix[np.argmin(distance[ix])]
        result.append(dict(state=str(state),index=int(best),distance=float(distance[best])))
    return sorted(result,key=lambda r:(r['distance'],r['state']))

def calibration_distances(train,states):
    out=[]
    for i,z in enumerate(train):
        mask=states!=states[i]
        if np.any(mask):out.append(float(np.min(np.sqrt(np.mean((train[mask]-z)**2,axis=1)))))
    return np.asarray(out)

def prepare():
    verify_plan();OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(status='posthoc_support_scope_locked',sources={n:sha(REPO/'reports/scripts'/n) for n in ('diagnose_round2_gate_support.py','test_diagnose_round2_gate_support.py')},
        inputs={n:sha(PARENT/n) for n in ('protocol.json','models.json','models_lock.json','verified_review.json','independent_audit.json','error_decomposition.json','test_predictions.npz')},
        training_sha256=sha(TRAIN/'public_local_predictions.npz'),
        scope='Explain all52 test doses with six false positives selected by the previous frozen error decomposition. Exposed, post-hoc diagnostic; no fitting, threshold changes, new scores, rollout or independent confirmation.',
        methods='Within each held-building fold, collapse six horizons to one unique dose. Frozen18-feature normalization; train-only raw11-feature normalization reported as metric sensitivity. Per-feature train min/max violations; RMS standardized nearest distance retaining distinct training checkpoints. Reference distance distribution excludes same-checkpoint training neighbors. Top3 neighbors plus nearest active/near-zero examples; training labels annotate neighbors only after distances computed.',
        reporting='Empirical nearest-distance ranks are descriptive, not an OOD gate. Additive standardized-feature logit terms reconstruct original score; association is not causal attribution. No range clipping, counterfactual feature edits, threshold selection, private telemetry or model updates.')
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:write(p,plan)
    print('GATE_SUPPORT_SCOPE_LOCKED',sha(p))

def load_doses(path):
    with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);keys=sorted(set(ids));first=np.array([np.flatnonzero(ids==k)[0] for k in keys])
    data={k:a[k][first] for k in ('x','case','origin','arm','building','window','climate')}
    data.update(ids=np.array(keys),state=np.array([f'{c}@{o}' for c,o in zip(data['case'],data['origin'])]),active=np.array([max(abs(a['y'][ids==k]))>1e-4 for k in keys]),max_effect=np.array([max(abs(a['y'][ids==k])) for k in keys]))
    if 'probability' in a:data['probability']=a['probability'][first]
    return data

def run():
    plan=json.loads((OUT/'protocol.json').read_text());verify_plan()
    for n,d in plan['sources'].items():assert sha(REPO/'reports/scripts'/n)==d
    for n,d in plan['inputs'].items():assert sha(PARENT/n)==d
    assert sha(TRAIN/'public_local_predictions.npz')==plan['training_sha256']
    train=load_doses(TRAIN/'public_local_predictions.npz');test=load_doses(PARENT/'test_predictions.npz');models=json.loads((PARENT/'models.json').read_text())['models']
    previous=json.loads((PARENT/'error_decomposition.json').read_text());oldcells={d['dose']:d['cell'] for d in previous['doses']};rows=[]
    for b,model in models.items():
        tr=train['building']!=b;te=np.flatnonzero(test['building']==b)
        if not len(te):continue
        assert b not in set(train['building'][tr])
        tx=train['x'][tr];c=model['classifier'];mean=np.array(c['mean']);scale=np.array(c['scale']);tz=(features(tx)-mean)/scale;states=train['state'][tr];cal=calibration_distances(tz,states)
        raw=tx[:,RAW_INDICES];rm=raw.mean(0);rs=np.maximum(raw.std(0),1e-8);rz=(raw-rm)/rs;rcal=calibration_distances(rz,states)
        for i in te:
            z=(features(test['x'][i:i+1])[0]-mean)/scale;rawz=(test['x'][i,list(RAW_INDICES)]-rm)/rs;neighbor=state_nearest(tz,z,states);rn=state_nearest(rz,rawz,states);excess=outside(z,tz);rawexcess=outside(rawz,rz)
            terms=z*np.array(c['weights'][1:]);intercept=float(c['weights'][0]);logit=intercept+float(terms.sum());score=float(c['constant']) if c['constant'] is not None else float(expit(logit));assert abs(score-test['probability'][i])<1e-12
            def annotated(n):
                j=n['index'];return dict(**n,dose=str(train['ids'][tr][j]),building=str(train['building'][tr][j]),active=bool(train['active'][tr][j]),max_effect_K=float(train['max_effect'][tr][j]))
            byclass={}
            distances=np.sqrt(np.mean((tz-z)**2,axis=1))
            for label in (False,True):
                ix=np.flatnonzero(train['active'][tr]==label)
                if len(ix):
                    j=ix[np.argmin(distances[ix])];byclass['active' if label else 'near_zero']=dict(dose=str(train['ids'][tr][j]),distance=float(distances[j]),state=str(states[j]),max_effect_K=float(train['max_effect'][tr][j]))
                else:byclass['active' if label else 'near_zero']=None
            rows.append(dict(dose=str(test['ids'][i]),state=str(test['state'][i]),building=b,cell=oldcells[str(test['ids'][i])],score=score,active=bool(test['active'][i]),max_effect_K=float(test['max_effect'][i]),
                model_range_violations=[dict(feature=NAMES[j],excess_standard_units=float(excess[j])) for j in np.flatnonzero(excess>1e-8)],
                raw_range_violations=[dict(feature=NAMES[j],excess_standard_units=float(rawexcess[j])) for j in np.flatnonzero(rawexcess>1e-8)],
                nearest_distance=neighbor[0]['distance'],distance_reference_percentile=float(100*np.mean(cal<=neighbor[0]['distance'])),nearest_checkpoints=[annotated(n) for n in neighbor[:3]],nearest_by_class=byclass,
                raw_nearest_distance=rn[0]['distance'],raw_distance_reference_percentile=float(100*np.mean(rcal<=rn[0]['distance'])),raw_nearest_checkpoints=[annotated(n) for n in rn[:3]],
                intercept=intercept,logit=logit,logit_terms={n:float(v) for n,v in zip(NAMES,terms)},largest_positive_terms=[dict(feature=NAMES[j],term=float(terms[j])) for j in np.argsort(-terms)[:4] if terms[j]>0],largest_negative_terms=[dict(feature=NAMES[j],term=float(terms[j])) for j in np.argsort(terms)[:4] if terms[j]<0]))
    assert len(rows)==52 and sum(r['cell']=='fp' for r in rows)==6
    summary={}
    for cell in ('tp','fp','tn','fn'):
        selected=[r for r in rows if r['cell']==cell]
        summary[cell]=dict(doses=len(selected),states=len(set(r['state'] for r in selected)),outside_model_ranges=sum(bool(r['model_range_violations']) for r in selected),outside_raw_ranges=sum(bool(r['raw_range_violations']) for r in selected),nearest_rank_above95=sum(r['distance_reference_percentile']>95 for r in selected),raw_nearest_rank_above95=sum(r['raw_distance_reference_percentile']>95 for r in selected))
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    colors={'tp':'#238b45','fp':'#cb181d','tn':'#888888','fn':'#6a51a3'}
    for cell in ('tn','fp','tp'):
        selected=[r for r in rows if r['cell']==cell]
        ax[0].scatter([r['distance_reference_percentile'] for r in selected],[r['score'] for r in selected],label=cell,color=colors[cell],s=22,alpha=.8)
        ax[1].scatter([r['raw_distance_reference_percentile'] for r in selected],[r['score'] for r in selected],label=cell,color=colors[cell],s=22,alpha=.8)
    for a,title in zip(ax,['Frozen 18-feature distance','Raw 11-feature sensitivity']):
        a.set_title(title);a.set_xlabel('Nearest-distance reference percentile');a.set_ylabel('Frozen classifier score');a.set_ylim(-.03,1.03);a.legend(frameon=False,fontsize=8);a.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):fig.savefig(OUT/('gate_support.'+ext),dpi=170)
    plt.close(fig)
    r=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),summary=summary,doses=rows,figure_sha256=sha(OUT/'gate_support.pdf'),scope=plan['scope'],limitations='Min/max inclusion and similar standardized inputs do not prove physical identifiability or label ambiguity. Distances reuse correlated features; raw-feature sensitivity is supplied. Six false positives share two states. This is an exposed post-hoc description, not a tested rejection gate.')
    write(OUT/'verified_review.json',r)
    lines=['# False-positive public support diagnosis','',plan['scope'],'',plan['methods'],'','| False-positive dose | Score | 18-feature rank | Raw rank | Outside model/raw ranges | Nearest train checkpoint/label |','|---|---:|---:|---:|---|---|']
    for d in rows:
        if d['cell']=='fp':
            n=d['nearest_checkpoints'][0];lines.append(f'| {d["dose"]} | {d["score"]:.6f} | {d["distance_reference_percentile"]:.2f} | {d["raw_distance_reference_percentile"]:.2f} | {len(d["model_range_violations"])}/{len(d["raw_range_violations"])} | {n["state"]}/{n["active"]} |')
    lines+=['',json.dumps(summary,indent=2),'',r['limitations'],'','Full public feature violations, closest distinct training checkpoints by class, train-normalized logit terms and sensitivity results are in verified_review.json. Existing models, threshold .5, test scores, background and old evidence remain unchanged. No simulator run or notebook export.']
    (REPO/'reports/ROUND2_GATE_SUPPORT_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);a=p.parse_args();prepare() if a.command=='prepare' else run()

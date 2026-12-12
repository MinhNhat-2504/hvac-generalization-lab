"""Fixed-budget development screen, with whole-building exclusion throughout."""
import json
from pathlib import Path
import numpy as np
from run_round2_deployment_gate import OUT as DEPLOY,REPO,read,sha,write,verify
from round2_reheat_shape import fit,predict
from round2_bounded_gate import predict_model as bounded_predict
from round2_deployment_gate import predict as ensemble_predict

OUT=DEPLOY.parent/'reheat_shape_development_20261204'
TRAIN=DEPLOY.parent/'local_valve_response'
BOUNDED=DEPLOY.parent/'bounded_gate_20261204'

def load_data():
    fields=('x','y','case','building','window','climate','origin','arm');parts=[]
    for path in (TRAIN/'public_local_predictions.npz',DEPLOY/'predictions.npz'):
        with np.load(path,allow_pickle=False) as f:parts.append({k:f[k] for k in fields})
    return {k:np.concatenate([p[k] for p in parts]) for k in fields}

def prepare():
    verify();OUT.mkdir(parents=True,exist_ok=True)
    sources=('round2_reheat_shape.py','test_round2_reheat_shape.py','run_round2_reheat_shape.py','audit_round2_reheat_shape.py')
    plan=dict(status='fixed_budget_development_only',sources={n:sha(REPO/'reports/scripts'/n) for n in sources},
        inputs={str(p.relative_to(REPO).as_posix()):sha(p) for p in (TRAIN/'public_local_predictions.npz',TRAIN/'verified_review.json',DEPLOY/'predictions.npz',DEPLOY/'verified_review.json',DEPLOY/'model.json',BOUNDED/'models.json')},
        data='All197original plus110examined new-building doses,307doses/9buildings. Whole query building excluded from EVERY fit/normalization/prototype/active curve. Original9case cohort now development, never independent confirmation again. No private telemetry/features.',
        budget='Two amplitude families: global nonnegative mixture of saturating dose basis times first-order growth(taus5,15,45min); conditional active-dose normalized-drive templates projected by equal-weight nonnegative isotonic regression. ONE new gate metric:13public physical coordinates excluding roomT/headcount/comfort/history, versus old18coordinate bounded-history metric. Fixed nearest3DISTINCTstates/RMSdistance/Gaussianlength.5/gate.5. No tuning, extra metric, tau, threshold or template search.',
        fitting='Same training fold and active label maxabs5..30min>1e-4K. Matched flexible-per-horizon NNLS baseline refit on identical active rows, with same dose basis, normalized columnRMS and ridge.001. NNLS training weights equal building then active checkpoint then dose/horizon. Global curve shares15nonnegativecoefficients across all6horizons. Conditional curve divides signed training response by q*max(water-SAT,0)/50*(candidate-reference), clips isotonic fit to>=0; nearest3distinct ACTIVE states, same physical metric. Predicted curve times querydrive. Horizon-independent state neighbors ensure monotone magnitude. This is a prior, not established universal physics; all opposing/decaying labels retained in errors.',
        primary='Fixed primary=new physical gate plus conditional monotone template. Report zero, matched baseline, shape-only(oldgate/globalcurve), gate-only(newgate/flexible), joint-global(newgate/globalcurve), primary, historical frozen forecast. Never switch primary to best development ablation.',
        historical='Old6buildings use their original excluded-building bounded model, not the contaminated ensemble. New3buildings use the already frozen6member ensemble. Historical comparator is not matched in training budget; separately report matched baseline.',
        gate='Primary must reduce equal-building contrastMAE>=10%versus best of zero/matched-baseline/historical, <=5%regression versus best comparator perbuilding/window/Phoenix. Active recall and flat specificity>=.8;>=3active states across>=2buildings,>=10flatdoses, bothwindows. Full9building exclusions required. All gates are DEVELOPMENT selection only.',
        next='Only if ALL development gates pass, fit ONE full-data model using identical fixed recipe, lock it and a new-building protocol BEFORE generation/labels. Otherwise stop without new cohort or controller. No notebook export or comfort/Kaggle claim.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==plan
    else:write(path,plan)
    return plan

def main():
    plan=prepare();assert not (OUT/'verified_review.json').exists(),'Existing results immutable; inspect rather than rerun'
    a=load_data();ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);buildings=sorted(set(a['building']))
    assert len(set(ids))==307 and len(buildings)==9
    names=('zero','matched_baseline','shape_only','gate_only','joint_global','primary','historical');pred={n:np.zeros(len(ids)) for n in names};scores={n:np.zeros(len(ids)) for n in ('old_gate','new_gate')};amps={n:np.zeros(len(ids)) for n in ('flexible','global_monotone','conditional_template')};folds={};historical=read(BOUNDED/'models.json')['models'];ensemble=read(DEPLOY/'model.json')
    for b in buildings:
        train=a['building']!=b;test=~train;m=fit(a['x'][train],a['y'][train],ids[train],states[train],a['building'][train]);s,p,amp=predict(m,a['x'][test]);folds[b]=dict(model=m,training_buildings=sorted(set(a['building'][train])),training_ids=sorted(set(ids[train])))
        for n,v in p.items():pred[n][test]=v
        for n,v in s.items():scores[n][test]=v
        for n,v in amp.items():amps[n][test]=v
        if b in historical:_,pred['historical'][test],_=bounded_predict(historical[b],a['x'][test])
        else:_,p=ensemble_predict(ensemble,a['x'][test]);pred['historical'][test]=p['primary']
        print('SHAPE_DEVELOPMENT_FOLD_COMPLETE',b,flush=True)
    metrics={};groups={'overall':np.ones(len(ids),bool)}
    for field in ('building','window','climate'):
        for value in sorted(set(a[field])):groups[field+':'+value]=a[field]==value
    for key,mask in groups.items():
        bs=sorted(set(a['building'][mask]));metrics[key]=dict(rows=int(mask.sum()),mae={n:float(np.mean([np.mean(abs(v[mask&(a['building']==b)]-a['y'][mask&(a['building']==b)])) for b in bs])) for n,v in pred.items()})
    confusions={};active_states=set();active_buildings=set()
    for name,prob in scores.items():
        cm=dict(tp=0,fn=0,fp=0,tn=0)
        for key in sorted(set(ids)):
            mask=ids==key;active=max(abs(a['y'][mask]))>1e-4;positive=prob[mask][0]>=.5;assert np.ptp(prob[mask])<1e-12
            if active:active_states.add(states[mask][0]);active_buildings.add(a['building'][mask][0])
            cm['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
        confusions[name]=dict(counts=cm,recall=cm['tp']/(cm['tp']+cm['fn']),specificity=cm['tn']/(cm['tn']+cm['fp']))
    best=lambda row:min(row['mae'][n] for n in ('zero','matched_baseline','historical'))
    gates=dict(overall_10pct=best(metrics['overall'])>0 and metrics['overall']['mae']['primary']<=.9*best(metrics['overall']),recall=confusions['new_gate']['recall']>=.8,specificity=confusions['new_gate']['specificity']>=.8,coverage=len(active_states)>=3 and len(active_buildings)>=2 and confusions['new_gate']['counts']['tn']+confusions['new_gate']['counts']['fp']>=10 and set(a['window'])=={'arrival','unoccupied'})
    for k,row in metrics.items():
        if k.startswith(('building:','window:')) or k=='climate:phoenix':gates[k]=row['mae']['primary']<=1.05*best(row)
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        raise TypeError(type(v).__name__)
    (OUT/'fold_models.json').write_text(json.dumps(folds,default=convert,indent=2)+'\n')
    np.savez_compressed(OUT/'predictions.npz',**a,**{'prediction_'+n:v for n,v in pred.items()},**{'score_'+n:v for n,v in scores.items()},**{'amplitude_'+n:v for n,v in amps.items()})
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'fold_models.json'),predictions_sha256=sha(OUT/'predictions.npz'),summary=dict(buildings=len(buildings),doses=len(set(ids)),rows=len(ids),states=len(set(states)),active_states=len(active_states)),metrics=metrics,confusions=confusions,gates=gates,passed=all(gates.values()),scope=plan['data'])
    write(OUT/'verified_review.json',result)
    print('SHAPE_DEVELOPMENT_RESULT',json.dumps(dict(summary=result['summary'],overall=metrics['overall'],confusions=confusions,gates=gates,passed=result['passed'])),flush=True)

if __name__=='__main__':main()

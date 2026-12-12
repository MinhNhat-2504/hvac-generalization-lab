"""Prelocked area/density development ablation; no simulator or controller."""
import json
import numpy as np
from run_round2_reheat_shape import OUT as PARENT,REPO,read,write,sha
from collect_round2_public_metadata import OUT as GEOMETRY
from round2_size_response import fit,predict

OUT=PARENT.parent/'size_response_development_20261204'
NAMES=('zero','historical','previous_primary','matched','gate_only','amplitude_only','primary')

def load():
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    g=read(GEOMETRY/'verified_review.json');lookup={r['state']:r for r in g['checkpoints']}
    a['area']=np.array([lookup[f'{c}@{o}']['area_m2'] for c,o in zip(a['case'],a['origin'])])
    return a

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=('round2_size_response.py','run_round2_size_response.py','audit_round2_size_response.py','test_round2_size_response.py','round2_reheat_shape.py','round2_grouped_reheat.py')
    inputs=[PARENT/n for n in ('predictions.npz','verified_review.json','independent_audit.json')]+[GEOMETRY/n for n in ('protocol.json','verified_review.json','independent_audit.json')]
    p=dict(status='prelocked_fixed_budget_development',sources={n:sha(REPO/'reports/scripts'/n) for n in sources},inputs={v.relative_to(REPO).as_posix():sha(v) for v in inputs},
        data='All307examined doses/46checkpoints/9buildings/1842horizon rows. Development only; no independent transfer claim. Same whole-building exclusions in every scaler, prototype, weight and amplitude fit. No rollout.',
        budget='ONE size metric: existing13physical features plus log(area/100m2) and log1p(100*q_est/area). ONE amplitude extension: concatenate existing5saturating valve/flow/water drive bases with those5times100/area, nonnegative ridge.001; six independent horizons. No exponent, coefficient, threshold, neighbor or model-family search. Size-free contribution remains learnable; inverse-area scaling is not imposed on the whole forecast.',
        fitting='Active label maxabs5..30min>1e-4K, active-only NNLS, training-fold column RMS, equal building then active checkpoint weights, same as parent. Train-dose-standardized gate; nearest3distinctcheckpoints/Gaussianlength.5/threshold.5. Additional metric coordinates can be redundant and alter distance weighting; no causal attribution.',
        primary='Fixed size gate plus mixed ordinary/size amplitude. Full2x2: matched physicalgate/ordinaryamplitude, gate_only, amplitude_only, primary. Also zero/historical/previous primary. Never switch primary after scoring.',
        geometry='Audited public room area mapping. q_est is proxy, not measured delivered airflow. Nominal flow constant2m3/s excluded as redundant. No effective capacitance/material/private state/identifier at inference. Unsupported geometry must reject rather than guess.',
        gates='Primary>=10%lower equal-building MAE versus best zero/historical/previous_primary/matched. <=5%regression versus same best comparator for EVERY building, bothwindows andPhoenix. Recall/specificity>=.8,>=3active checkpoints on>=2buildings,>=10flatdoses,bothwindows. These are development selection gates only.',
        next='Only if ALL pass, separately lock full-data deployment model and fresh-building protocol BEFORE generating confirmation. No automatic controller/notebook. Otherwise report and stop without new cohort.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p
    else:write(path,p)
    return p

def metrics(a,pred,scores):
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])
    groups={'overall':np.ones(len(ids),bool)}
    for field in ('building','window','climate'):
        for val in sorted(set(a[field])):groups[field+':'+val]=a[field]==val
    result={}
    for key,mask in groups.items():
        result[key]=dict(rows=int(sum(mask)),mae={n:float(np.mean([np.mean(abs(v[mask&(a['building']==b)]-a['y'][mask&(a['building']==b)])) for b in sorted(set(a['building'][mask]))])) for n,v in pred.items()})
    cm={};active_states=set();active_buildings=set()
    for name,score in scores.items():
        counts=dict(tp=0,fn=0,fp=0,tn=0)
        for k in sorted(set(ids)):
            mask=ids==k;label=max(abs(a['y'][mask]))>1e-4;assert np.ptp(score[mask])<1e-12;positive=score[mask][0]>=.5
            if label:active_states.add(states[mask][0]);active_buildings.add(a['building'][mask][0])
            counts['tp' if label and positive else 'fn' if label else 'fp' if positive else 'tn']+=1
        cm[name]=dict(counts=counts,recall=counts['tp']/(counts['tp']+counts['fn']),specificity=counts['tn']/(counts['tn']+counts['fp']))
    best=lambda row:min(row['mae'][n] for n in ('zero','historical','previous_primary','matched'))
    gates=dict(overall_10pct=best(result['overall'])>0 and result['overall']['mae']['primary']<=.9*best(result['overall']),recall=cm['size']['recall']>=.8,specificity=cm['size']['specificity']>=.8,coverage=len(active_states)>=3 and len(active_buildings)>=2 and cm['size']['counts']['tn']+cm['size']['counts']['fp']>=10 and set(a['window'])=={'arrival','unoccupied'})
    for k,row in result.items():
        if k.startswith(('building:','window:')) or k=='climate:phoenix':gates[k]=row['mae']['primary']<=1.05*best(row)
    return result,cm,gates

def main():
    plan=prepare();assert not (OUT/'verified_review.json').exists(),'Immutable completed output'
    a=load();ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])
    pred={n:np.zeros(len(ids)) for n in NAMES};pred['historical']=a['prediction_historical'];pred['previous_primary']=a['prediction_primary'];scores={n:np.zeros(len(ids)) for n in ('physical','size')};amps={n:np.zeros(len(ids)) for n in ('ordinary','size')};folds={}
    for b in sorted(set(a['building'])):
        train=a['building']!=b;test=~train;m=fit(a['x'][train],a['y'][train],a['area'][train],ids[train],states[train],a['building'][train]);s,am,p=predict(m,a['x'][test],a['area'][test])
        folds[b]=dict(model=m,training_ids=sorted(set(ids[train])),training_buildings=sorted(set(a['building'][train])))
        for n,v in p.items():pred[n][test]=v
        for n,v in s.items():scores[n][test]=v
        for n,v in am.items():amps[n][test]=v
        print('SIZE_FOLD_COMPLETE',b,flush=True)
    np.testing.assert_allclose(pred['matched'],a['prediction_gate_only'],atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(scores['physical'],a['score_new_gate'],atol=1e-12,rtol=1e-12)
    mm,cm,gates=metrics(a,pred,scores)
    (OUT/'fold_models.json').write_text(json.dumps(folds,default=lambda v:v.tolist(),indent=2)+'\n')
    np.savez_compressed(OUT/'predictions.npz',**{k:a[k] for k in ('x','y','case','building','window','climate','origin','arm','area')},**{'prediction_'+k:v for k,v in pred.items()},**{'score_'+k:v for k,v in scores.items()},**{'amplitude_'+k:v for k,v in amps.items()})
    r=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'fold_models.json'),predictions_sha256=sha(OUT/'predictions.npz'),metrics=mm,confusions=cm,gates=gates,passed=all(gates.values()),scope=plan['data'])
    write(OUT/'verified_review.json',r);print('SIZE_RESULT',json.dumps(r),flush=True)

if __name__=='__main__':main()

"""Predeclared breakdown of examined arrival response-prediction errors."""
import json
import numpy as np
from run_round2_size_response import OUT as PARENT,REPO,read,sha,write
from round2_arrival_accounting import annotations,account,VARIANTS

OUT=PARENT.parent/'size_arrival_diagnosis_20261204'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    names=('round2_arrival_accounting.py','test_round2_arrival_accounting.py','analyze_round2_size_arrival.py','audit_round2_size_arrival.py','round2_gate_error_components.py')
    plan=dict(status='post_test_diagnostic_scope',sources={n:sha(REPO/'reports/scripts'/n) for n in names},
        inputs={str((PARENT/n).relative_to(REPO).as_posix()):sha(PARENT/n) for n in ('protocol.json','verified_review.json','independent_audit.json','fold_models.json','predictions.npz')},
        scope='Read-only post-test diagnosis of all307examined doses/46states/9buildings. Arrival priority but allwindows retained. No fitting, thresholds, feature/model changes, rollouts, private inputs, new confirmation or controller.',
        accounting='Dose active label frozen using ALLsix horizons maxabs>1e-4K before any slicing; frozen gate.5. TP/FN/FP/TN cell contributions use common equal-building group weights. Also checkpoint-balanced sensitivity. FN/TN prediction=zero so excess versuszero exactly0; missed-response absolute error is not excess. Raw contrastMAE is NOT occupied comfort loss.',
        groups='All originalparent overall/building/window/climate groups; all46states; sixhorizons; increase/decrease candidate-reference; fixed magnitude bins(0,.025],(.025,.05],(.05,1]; arrival crossed separately with EVERY building/state/climate/direction/bin/horizon; no outcome-selected cases. Within-group weights recomputed, no adding separately normalized groupMAEs.',
        comparison='All fixed2x2 variants:matchedphysicalgate+ordinaryamp, sizegateonly, sizeamplitudeonly, jointprimary. Exact symmetric2x2 error attribution:gate=.5[(gateonly-matched)+(primary-amponly)], amplitude=.5[(amponly-matched)+(primary-gateonly)]. Sum equalsprimary-minusmatched under identical groupweights. Descriptive accounting, not causalidentification or variantpromotion.',
        detail='All307doses retain six true/predicted effects, signed valve delta, area,qproxy andscores; perstateprofiles give mean curves across all doses and label-defined active doses. TPsign/magnitude comparisons require abs horizontruth>1e-4K; comparisons tolerance1e-12. No effect ratios nearzero, fitted corrections, CIs or pvalues from repeated rows.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==plan
    else:write(path,plan)
    return plan

def groups(a,states):
    delta=a['x'][:,8]-a['x'][:,2];mag=abs(delta)
    labels=dict(direction=np.where(delta>0,'increase','decrease'),dose_bin=np.where(mag<=.025+1e-12,'le025',np.where(mag<=.05+1e-12,'025to05','gt05')),
                horizon=a['x'][:,9].astype(int).astype(str),state=states)
    masks={'overall':np.ones(len(delta),bool)}
    for field in ('building','window','climate','direction','dose_bin','horizon','state'):
        values=a[field] if field in a else labels[field]
        for v in sorted(set(values)):
            m=values==v;masks[field+':'+str(v)]=m
            if field!='window' and (m&(a['window']=='arrival')).any():masks['arrival|'+field+':'+str(v)]=m&(a['window']=='arrival')
    return masks,labels

def main():
    plan=prepare();assert not (OUT/'verified_review.json').exists(),'Completed evidence immutable'
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids,states,cells=annotations(a);masks,labels=groups(a,states);result={};sensitivity={}
    for key,mask in masks.items():
        result[key]=account(a,mask,cells);sensitivity[key]=account(a,mask,cells,states)
    parent=read(PARENT/'verified_review.json')
    for key,row in parent['metrics'].items():
        for n in VARIANTS:assert abs(result[key]['variants'][n]['mae_K']-row['mae'][n])<1e-12
        assert abs(result[key]['zero_mae_K']-row['mae']['zero'])<1e-12
    doses=[]
    for key in sorted(set(ids)):
        ix=np.flatnonzero(ids==key);ix=ix[np.argsort(a['x'][ix,9])];i=ix[0];x=a['x'][i]
        doses.append(dict(dose=key,state=states[i],building=a['building'][i],window=a['window'][i],climate=a['climate'][i],direction=labels['direction'][i],dose_bin=labels['dose_bin'][i],
            delta=float(x[8]-x[2]),reference_valve=float(x[2]),candidate_valve=float(x[8]),area_m2=float(a['area'][i]),estimated_flow=float(x[1]),SAT_K=float(x[3]),water_K=float(x[4]),room_received_K=float(x[0]),horizons=a['x'][ix,9].tolist(),truth_K=a['y'][ix].tolist(),
            predictions_K={n:a['prediction_'+n][ix].tolist() for n in VARIANTS},amplitudes_K={n:a['amplitude_'+n][ix].tolist() for n in ('ordinary','size')},scores={n:float(a['score_'+n][i]) for n in ('physical','size')},cells={n:cells[n][i] for n in VARIANTS}))
    profiles={}
    for state in sorted(set(states)):
        mask=states==state;active=np.isin(cells['matched'],['tp','fn']);curves={}
        for selection,choose in (('all',mask),('active',mask&active)):
            curves[selection]={}
            for name,values in [('truth',a['y'])]+[(n,a['prediction_'+n]) for n in VARIANTS]:
                curves[selection][name]=[None if not (choose&(a['x'][:,9]==h)).any() else float(np.mean(values[choose&(a['x'][:,9]==h)])) for h in (5,10,15,20,25,30)]
        profiles[state]=dict(window=str(a['window'][mask][0]),curves=curves)
    r=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),groups=result,checkpoint_balanced=sensitivity,doses=doses,profiles=profiles,scope=plan['scope'])
    write(OUT/'verified_review.json',r)
    print(json.dumps({k:result[k] for k in ('window:arrival','arrival|direction:increase','arrival|direction:decrease')},indent=2))

if __name__=='__main__':main()

"""Read-only history support matching; no new classifier or response forecast."""
import json
import numpy as np
from analyze_round2_size_arrival import OUT as ARRIVAL,PARENT,REPO,read,write,sha
from collect_round2_public_metadata import OUT as GEOMETRY
from round2_public_operating_history import project,summarize,events,FEATURES
from round2_size_response import features
from round2_reheat_shape import nearest

OUT=PARENT.parent/'operating_history_support_20261204'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);geometry=read(GEOMETRY/'protocol.json')
    inputs=[ARRIVAL/n for n in ('protocol.json','verified_review.json','independent_audit.json')]+[PARENT/n for n in ('protocol.json','predictions.npz','verified_review.json','fold_models.json')]+[GEOMETRY/'protocol.json']
    for case in geometry['cases']:
        path=REPO/case['trace'];assert sha(path)==case['trace_sha256'];inputs.append(path)
    policy=REPO/'experiments/round2/baselines_20261202_v2/policies/V12.py';extractor=REPO/'reports/scripts/round2_online_reheat.py';inputs.extend([policy,extractor])
    names=('round2_public_operating_history.py','test_round2_public_operating_history.py','analyze_round2_operating_history.py','audit_round2_operating_history.py','round2_size_response.py','round2_reheat_shape.py')
    p=dict(status='post_test_public_history_diagnosis',sources={n:sha(REPO/'reports/scripts'/n) for n in names},inputs={v.relative_to(REPO).as_posix():sha(v) for v in inputs},
        scope='All46checkpoints/307examined doses/27public prefixes/9buildings. Read-only past public data, no fit of response, classifier, thresholds or controller; no new simulation/confirmation.',
        causal='For checkpoint indexo use only prefix rows0..o and whitelist index/raw/received_temperature/headcount/comfort/pump/command. Explicitly never read next_received_temperature at current frame or ANY branch/private telemetry as history. Current action known at decision allowed; all future prefix suffixes excluded. Natural events requiret+2<=o for aged-sensor increments.',
        semantics='raw=[qproxy,valvecommand,supplyproxy,publicwatersensor,pressurecommand] from frozen public_inputs. Supplyproxy is estimated min(commandSAT,mixedair), NOT direct SATsensor; qproxyNOTdeliveredflow. Fancommand decoded using frozen V12 public AHU numeric-position mapping, not actualfan speed. Damper and direct delivered airflow/SAT observations not separately preserved in this prefix; do not invent them. Area not effectivecapacitance.',
        history='Fixed30/60/180min windows6/12/36steps inclusiveendpoints. Fourteen summaries:valvemean,std,change,zerofraction,qmean,std,supplychange,waterchange,receivedTchange,pumpfraction,fancommandfraction,comforttransitioncount,headcountchange,valvetotalvariation. Preserve37lastpublicframes and all natural|deltavalve|>.01 events over180min; reporttemperatureincrementsat t+1/t+2 and concurrent supply/water/flow/load flags, never causalcoefficients.',
        matching='For every307uniquequerydoses exclude entire querybuilding from all descriptor scales and neighbors. Two fixed descriptive metrics:15public physical/area coordinates (reproduces prior size-gate metric) versus those15plus14fixed60minhistorysummaries; train-DOSE mean/std withfloor1e-8, RMSdistance, nearest dose perdistincttrainingcheckpoint, top3. Labels displayed AFTERmatching only. No newvotes,thresholds,predictions,gatepassingclaim or hyperparametersearch. Allneighbors saved,notonlyfavorable.',
        limitations='Histories identical within a checkpoint cannot alone distinguish candidate directions. Naturalvalvechanges confounded byPI/SAT/water/background. Nearest-support differences are descriptive, notcalibratedOODscores or proofinformationis sufficient/insufficient. Retainzero andoriginal forecast unchanged.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p
    else:write(path,p)
    return p,geometry

def main():
    plan,geom=prepare();assert not (OUT/'verified_review.json').exists(),'Immutable completed result'
    arrival=read(ARRIVAL/'verified_review.json');traces={}
    for item in geom['cases']:
        key=item['building']+'__'+item['weather'];d=read(REPO/item['trace']);traces[key]=d
    records={};hist={}
    for dose in arrival['doses']:
        statekey=dose['state']
        if statekey in records:continue
        case,origin=statekey.split('@');trace=traces[case];state=next(s for s in trace['states'] if s['index']==int(origin));a=project(trace,state)
        np.testing.assert_allclose(a[-1,1:6],state['public_origin']['raw_flow_valve_supply_water_pressure'][state['target']],atol=0,rtol=0)
        rec=dict(state=statekey,case=case,origin=int(origin),vav=state['vav'],building=dose['building'],window=dose['window'],climate=dose['climate'],area_m2=dose['area_m2'],
            feature_names=list(FEATURES),summaries={str(steps*5):summarize(a,steps).tolist() for steps in (6,12,36)},past37=a[-37:].tolist(),natural_events=events(a))
        records[statekey]=rec;hist[statekey]=summarize(a,12)
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);unique=sorted(set(ids));first=np.array([np.flatnonzero(ids==key)[0] for key in unique])
    x=a['x'][first];area=a['area'][first];bs=a['building'][first];ss=states[first];active=np.array([max(abs(a['y'][ids==key]))>1e-4 for key in unique]);frozen=features(x,area);h=np.array([hist[s] for s in ss]);descriptors={'current_size':frozen,'with_history':np.column_stack([frozen,h])};neighbors={};folds={}
    for b in sorted(set(bs)):
        train=bs!=b;test=~train;folds[b]={}
        for name,raw in descriptors.items():
            mean=raw[train].mean(0);scale=np.maximum(raw[train].std(0),1e-8);z=(raw-mean)/scale;folds[b][name]=dict(mean=mean.tolist(),scale=scale.tolist(),training_doses=np.array(unique)[train].tolist())
            for i in np.flatnonzero(test):
                ix,w=nearest(z[train],ss[train],z[i]);mapped=np.flatnonzero(train)[ix];neighbors.setdefault(unique[i],{})[name]=[dict(dose=unique[j],state=str(ss[j]),building=str(bs[j]),rms_distance=float(np.sqrt(np.mean((z[j]-z[i])**2))),active=bool(active[j])) for j in mapped]
    r=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),feature_names=list(FEATURES),summary=dict(states=len(records),doses=len(unique),cases=len(traces),buildings=len(set(bs)),natural_events=sum(len(v['natural_events']) for v in records.values()),simulation_steps=0),records=records,neighbors=neighbors,folds=folds,scope=plan['scope'])
    write(OUT/'verified_review.json',r);print('PUBLIC_HISTORY_SUPPORT_COMPLETE',json.dumps(r['summary']),flush=True)

if __name__=='__main__':main()

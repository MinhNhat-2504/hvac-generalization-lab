"""Four exposed-case causal signal-expert readouts, no new simulator run."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,CASES,sha,write
from round2_signal_experts import SignalExperts

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'signal_experts'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=('round2_signal_experts.py','test_round2_signal_experts.py','analyze_round2_signal_experts.py','review_round2_signal_experts.py')
    inputs={}
    for case in CASES:
        key='__'.join(case)
        for folder in ('online_reheat','room_dynamics','hybrid_forecast','history_background','schedule_forcing'):
            p=BASE/folder/(key+'.npz');meta=json.loads(p.with_suffix('.json').read_text())
            if sha(p)!=meta['arrays_sha256']:raise ValueError('Unverified archived input '+str(p))
            inputs[str(p.relative_to(REPO)).replace('\\','/')]=sha(p)
    plan=dict(sources={n:sha(REPO/'reports/scripts'/n) for n in sources},inputs=inputs,cases=CASES,steps=1152,
        reviewed_methods={n:sha(REPO/'reports'/n) for n in ('ROUND2_HYBRID_FORECAST_20261203.md','ROUND2_ANCHORED_FORCING_20261203.md','ROUND2_HISTORY_BACKGROUND_20261203.md','ROUND2_GROUP_READOUT_SHADOW_20261203.md')},
        model='Threeindependentsignalsperregion:old21shape-bankreadout,receivedlineartrend,persistence. No hand-codedfan/mode switch. PrequentialabsoluteerrorEWMA.99,normalizedbyPREVIOUSold-bankabsolute-errorEWMAfloor.01K;normalizedlossclipped10,softmaxtemperature.25,minimum48arrivedlabelselseoldbankexact. ScaleupdatedAFTERscoringlabel;resetperepisode. Onefixedconfiguration,notparametergrid. No gain/head/controllerchange.',
        timing='Atorigini,receiveCURRENTpublicagedsensorT_i(persistencecomponent);thislabelsONLYqueuedpredictionfromi-1. Thenscore/updateoldpredictions,issuecurrent3-waymixturebeforequeue. Current/futuretargetneverreadfromtargetarrayingeneration. Lasttargetusedforevaluationonly,nolearnerupdate. Same1151current-stateestimatespercase,NOT30min/actuatorresponsevalidation.',
        comparisons='Fullprefix baselines persistence/trend/oldbank/correctedlinear/fixedhybrid. Exacttarget/orderchecks. Additionalcommon881-frame comparisonwitholdmodecurveandhistory+mode;notdiscardoldstrongerfailedheads. Earlierfixedhybridper-caseandactive30minfailuresremain;history+modeoccupied/percasefailuresremain.',
        gates='Sixfixedgates:pooledoverallMAE>=5%belowbestfullprefixcomparator;pooledoccupied>=5%belowbest;eachcaseoverall<=1.01best;pooledarrival864..871<=bestAND eachcasearrival<=1.05best;eachcaseoccupied<=1.05best;shared881pooledoverallANDoccupied<=1.01bestincludingmodecurve/history+mode. Fullfinitecoverage,normalizedweights,causal-labelparity,warmupfallbackrequiredchecks. No relaxedoldgates/new30minqualification/independentconfirmation.')
    lock=OUT/'protocol.json';expected=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Signal expert protocol differs')
    if not lock.exists():write(lock,expected)
    for case in CASES:
        key='__'.join(case)
        with np.load(BASE/'online_reheat'/(key+'.npz'),allow_pickle=False) as a:ix=a['index'];p=a['predictions']
        model=SignalExperts(p.shape[2]);values=[];weights=[];samples=[]
        for k,i in enumerate(ix):
            # p[k,0] is the sensor currently received, not future target[k].
            model.observe(p[k,0],int(i));signals=np.stack([p[k,4],p[k,1],p[k,0]],axis=1)
            forecast,w=model.predict(signals);values.append(forecast);weights.append(w);samples.append(model.samples)
            model.queue(signals,int(i))
        path=OUT/(key+'.npz');np.savez_compressed(path,index=ix,prediction=values,weights=weights,samples=samples,final_loss=model.loss,final_scale=model.scale)
        write(path.with_suffix('.json'),dict(status='shadow_recorded',protocol_sha256=sha(lock),arrays_sha256=sha(path),updates=model.samples,
            scope='Causal current-state readout only; no temperature targets loaded, no simulation or action/gain changes.'))
    print('SIGNAL_EXPERT_SHADOW_COMPLETE_FOUR_CASES; unchanged V12')


if __name__=='__main__':main()

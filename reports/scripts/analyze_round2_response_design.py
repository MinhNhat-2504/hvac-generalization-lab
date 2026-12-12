"""Source/verified-evidence comparison before changing any learner."""
import json
import numpy as np
from analyze_round2_operating_history import OUT as HISTORY,ARRIVAL,PARENT,REPO,read,sha,write
from round2_response_design_review import heat_bank,thresholds,input_support
from round2_online_reheat import SHAPES

OUT=HISTORY.parent/'response_design_review_20261204_v2'
OLD=('online_reheat','reheat_identifiability','reheat_increment','anchored_reheat','reheat_group_readout','grouped_reheat','reheat_shape_development_20261204','size_response_development_20261204')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[HISTORY/n for n in ('protocol.json','verified_review.json','independent_audit.json')]+[ARRIVAL/'verified_review.json',PARENT/'predictions.npz']
    for name in OLD:paths.extend([HISTORY.parent/name/'protocol.json',HISTORY.parent/name/'verified_review.json'])
    source=('round2_response_design_review.py','test_round2_response_design_review.py','analyze_round2_response_design.py','audit_round2_response_design.py','round2_online_reheat.py','run_round2_online_reheat.py','review_round2_online_reheat.py','round2_reheat_increment.py','run_round2_anchored_reheat.py','round2_group_readout.py','round2_grouped_reheat.py','round2_reheat_shape.py','round2_size_response.py')
    p=dict(status='pre_model_source_and_input_design_diagnosis',sources={n:sha(REPO/'reports/scripts'/n) for n in source},inputs={v.relative_to(REPO).as_posix():sha(v) for v in paths},
        scope='Compare8prior verified study families and all46past public histories/307examined localdoses. No response/forecast fitting, learner mutation, new hypothesis grid, thresholds, voting/readout or simulation. Post-test descriptive design review, not independent confirmation.',
        expressivity='Use EXACTold21(alpha,cap)bank and compute heatproxy(candidate)-heatproxy(reference) from current qproxy/SATproxy/watersensor/pressure. No learned gains/temperature conversion. Record21x307proxycontrasts; nonzero tolerance1e-12 inPROXYunits, observedactive maxabs public5..30min>1e-4K. For everycheckpoint count family members matching the entire observed binarypattern; this is posthocexistence,NOTmodelselection/calibration/prediction accuracy. KeepALLmembers/states, no selecting best member fordeployment.',
        projection='For each46states use37last past frames,36differences ofold21heatproxies. Input-only descriptive OLS projects ontointercept and9standardizeddifferences:qproxy,supplyproxy,watersensor,pressurecommand,agedreceivedT,headcount,comfort,pump,fancommand. rcond1e-10,scale floor1e-8; rawenergy<=1e-20undefined. Residualrank tolerance max(smax*1e-10,1e-12). No future temperatures, branchlabels or outcomes inprojection. Reconstruction uses current-prefixraw construction, NOTa replayofoldlearner delayedcontext/eligibleupdate trace.',
        interpretation='Oldmincapbank alreadyexpresses directional/asymmetric finitechanges. Differential residualgain cannot identify absoluteoffset; correct anchoring stillfailed. Lowexpertspread and48samples/8changes are notcalibrated counterfactual uncertainty or independentexcitation. Projectionrank/energy aredescriptive,notproofcausalidentifiability. Metricsfromonline absoluteTforecast versus pairedbranchcontrast aredifferentestimands andmustnotbe ranked numerically.',
        decision='Do NOTaddanothersaturationbank/historyweight sweep now. Specifyaction-conditioned pairedcontrast(targetzeroatcandidate=reference), delayedpublic-label causal learning, nuisanceadjusted excitation, candidate-specific support/setdisagreement andexplicitunchangedbackgroundfallback. Priorheads/anchoring/grouping remaincontrols. A separatelylocked futureimplementation protocol must define exact fit/supportsettings before scoring; this reviewdoesnotimplementorqualify it.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p
    else:write(path,p)
    return p

def historical():
    old={n:read(HISTORY.parent/n/'verified_review.json') for n in OLD}
    assert all(v['status']=='complete_verified' for v in old.values())
    online=old['online_reheat'];ident=old['reheat_identifiability'];inc=old['reheat_increment'];anchor=old['anchored_reheat'];group=old['reheat_group_readout']
    return dict(online=dict(overall={n:v['mae'] for n,v in online['metrics']['overall'].items()},arrival={n:v['mae'] for n,v in online['metrics']['arrival'].items()},gates_pass=sum(online['gates'].values()),gates_total=len(online['gates']),active_fraction=online['active_occupied_reheat_fraction']),
        identifiability={k:ident[k] for k in ('terminal_effective_hypotheses','weighted_spread_K','fraction_error_above_max_3spread_001K','exact_nonlinear_identifiability_established')},
        increment=dict(overall={n:v['mae'] for n,v in inc['scores']['overall'].items()},gates_pass=sum(inc['gates'].values()),gates_total=len(inc['gates'])),
        anchored=dict(overall={n:v['mae'] for n,v in anchor['scores']['overall'].items()},gates_pass=sum(anchor['gates'].values()),gates_total=len(anchor['gates']),checks=anchor['checks']),
        group_readout=dict(gates=group['gates'],passed=group['one_case_readout_screen_pass'],changes=group['actual_changed_predictions']),
        grouped=dict(passed=old['grouped_reheat']['passed'],scores=old['grouped_reheat']['scores'],limitations=old['grouped_reheat']['limitations']),
        shape=dict(passed=old['reheat_shape_development_20261204']['passed'],overall=old['reheat_shape_development_20261204']['metrics']['overall'],gates=old['reheat_shape_development_20261204']['gates']),
        size=dict(passed=old['size_response_development_20261204']['passed'],overall=old['size_response_development_20261204']['metrics']['overall'],gates=old['size_response_development_20261204']['gates']))

def main():
    prepare();assert not (OUT/'verified_review.json').exists(),'Immutable completed review'
    histories=read(HISTORY/'verified_review.json');arrival=read(ARRIVAL/'verified_review.json');rows=[];states={}
    for d in arrival['doses']:
        raw=np.array([[d['estimated_flow'],d['reference_valve'],d['SAT_K'],d['water_K'],0.]])
        # Pressure is public input x[5]; reuse exact previously verified dose identity.
        if 'arrays' not in locals():
            with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
            lookup={f'{c}@{o}@{v}':i for i,(c,o,v) in enumerate(zip(arrays['case'],arrays['origin'],arrays['arm']))}
        raw[0,4]=arrays['x'][lookup[d['dose']],5]
        change=(heat_bank(raw,np.array([d['candidate_valve']]))-heat_bank(raw,np.array([d['reference_valve']])))[0]
        active=max(abs(np.array(d['truth_K'])))>1e-4
        rows.append(dict(dose=d['dose'],state=d['state'],building=d['building'],window=d['window'],direction=d['direction'],delta=d['delta'],raw=raw[0].tolist(),reference=d['reference_valve'],candidate=d['candidate_valve'],observed_active=bool(active),proxy_contrasts=change.tolist(),proxy_nonzero=(abs(change)>1e-12).tolist()))
    for key,rec in histories['records'].items():
        selected=[v for v in rows if v['state']==key];truth=np.array([v['observed_active'] for v in selected]);patterns=np.array([v['proxy_nonzero'] for v in selected]);matches=np.all(patterns==truth[:,None],axis=0)
        rr=np.array(selected[0]['raw'])[None,:]
        states[key]=dict(doses=[v['dose'] for v in selected],observed_active_doses=int(sum(truth)),matching_member_indices=np.flatnonzero(matches).tolist(),matching_members=int(sum(matches)),effective_proxy_thresholds=thresholds(rr)[0].tolist(),input_support=input_support(rec['past37']))
    result=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),old_shapes=list(SHAPES),historical=historical(),doses=rows,states=states,summary=dict(states=len(states),doses=len(rows),bank_members=21,response_fits=0,simulation_steps=0),scope=read(OUT/'protocol.json')['scope'])
    write(OUT/'verified_review.json',result);focus=states['building_train_7__phoenix_3@865'];print('RESPONSE_DESIGN_REVIEW_COMPLETE',json.dumps(dict(summary=result['summary'],phoenix=focus)),flush=True)

if __name__=='__main__':main()

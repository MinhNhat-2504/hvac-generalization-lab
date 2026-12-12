"""Frozen group-prior readout shadow on recorded pre-label expert forecasts."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write
from round2_group_readout import group_readout

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'reheat_group_readout'
PARENT=BASE/'online_reheat/building_train_1__denver_7.npz'


def main():
    OUT.mkdir(parents=True,exist_ok=True);manager=BASE/'reheat_group_manager';trace=BASE/'reheat_input_trace'
    mr=json.loads((manager/'verified_review.json').read_text());tr=json.loads((trace/'verified_review.json').read_text())
    if mr['status']!='complete_verified' or tr['status']!='complete_verified':raise ValueError('Unverified parent')
    for file,digest in ((manager/'manager_trace.npz',mr['arrays_sha256']),(trace/'public_trace.npz',tr['arrays_sha256'])):
        if sha(file)!=digest:raise ValueError('Parent input differs')
    meta=json.loads(PARENT.with_suffix('.json').read_text())
    if sha(PARENT)!=meta['arrays_sha256']:raise ValueError('Original forecasts differ')
    sources=('round2_group_readout.py','test_round2_group_readout.py','analyze_round2_group_readout.py','review_round2_group_readout.py')
    plan=dict(sources={n:sha(REPO/'reports/scripts'/n) for n in sources},
        input_sha256={str(p.relative_to(REPO)).replace('\\','/'):sha(p) for p in (manager/'manager_trace.npz',manager/'verified_review.json',trace/'public_trace.npz',trace/'verified_review.json',PARENT)},
        formula='q_i=(w_i/n_group(i))/sum_j(w_j/n_group(j));retainall21experts/gainsandwithin-groupweight ratios. Groupsarecurrent-queryinput-onlymanagerdecisions. No poolinggain orlabellearning. Decomposeweightedpredictionvarianceintowithinandbetweengroupvariance,notcalibratedCI.',
        activation='ApplyonlymanageractiveANDoldlearnerreadyANDall21groupIDsresolved. Otherwiseoldprediction/weights exact. Singleton-only anddisabledreadoutalsooldpredictionexact. Staticgroupcontrolsamereadoutwithscheduled-onlygroups;dynamicprimary usesadaptivegroups. Pre-labelweights/expertforecasts frozen;managerdecisionsdonotdependontargetlabels/readouterrors.',
        timing='One-step reconstruction ofphysicalCURRENTtemperaturefrom5min-agedroom sensor;targetisnextreceivedpublicsensor. This isNOT30minthermalforecast/response/controlvalidation. Lasttargetnotconsumedbyoriginallearnerusedforevaluationonly. No new simulation.',
        gates='Fivefixedprimarygates: active MAE>=5%improvementvsoldweights;occupied-reheat MAE>=5%improvementvsbestpersistence/trend/aligned/correctedlinear/oldweights/staticgroup;overallANDoccupiedMAE<=1.01oldweights;arrival864..871MAE<=oldweights;allregionswith>=24activepoints MAE<=1.05oldweights(requireatleastone). Allfinitecoverage/fallbackparity/normalizednonnegativeweights/varianceidentityrequiredchecks. No changinggates/weighttemperatureorselectingstaticifdynamicfails.',
        scope='One already-exposedDenver7developmentcase;readout-onlyshadow,current-statecheck.Notindependentconfirmation,30minqualification,comfort/Kaggle/V13.')
    lock=OUT/'protocol.json';expected=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Readout protocol differs')
    if not lock.exists():write(lock,expected)
    # No target temperatures are loaded in this readout generation stage.
    with np.load(trace/'public_trace.npz',allow_pickle=False) as a:ix=a['index'];experts=a['expert_temperature'][:,:,1:];w=a['weights']
    with np.load(manager/'manager_trace.npz',allow_pickle=False) as a:m={k:a[k] for k in ('index','active','dynamic_groups','static_groups')}
    with np.load(PARENT,allow_pickle=False) as a:old=a['predictions'][:,4];ready=a['ready'];parent_ix=a['index']
    if not np.array_equal(ix,parent_ix) or not np.array_equal(ix[1:],m['index']):raise ValueError('Readout origin mismatch')
    delta=experts-experts[:,:,0:1];reconstructed=experts[:,:,0]+np.sum(w*delta,axis=2)
    max_old=float(np.max(abs(reconstructed[ready]-old[ready])))
    if max_old>1e-10:raise ValueError('Pre-label old readout parity failed')
    pred=np.stack([old.copy(),old.copy(),old.copy()],axis=1);applied=np.zeros_like(old,dtype=bool);static_applied=applied.copy()
    within=np.zeros_like(old);between=np.zeros_like(old);total=np.zeros_like(old);q=w.copy()
    for k in range(1,len(ix)):
        for z in range(old.shape[1]):
            enabled=bool(m['active'][k-1,z] and ready[k,z]);p=experts[k,z];weight=w[k,z]
            d=group_readout(p,weight,m['dynamic_groups'][k-1,z],old[k,z],enabled)
            s=group_readout(p,weight,m['static_groups'][k-1,z],old[k,z],enabled)
            disabled=group_readout(p,weight,m['dynamic_groups'][k-1,z],old[k,z],False)
            if disabled['prediction']!=old[k,z] or not np.array_equal(disabled['weights'],weight):raise ValueError('Disabled readout differs')
            pred[k,1,z]=s['prediction'];pred[k,2,z]=d['prediction'];applied[k,z]=d['applied'];static_applied[k,z]=s['applied']
            q[k,z]=d['weights'];within[k,z]=d['within_variance'];between[k,z]=d['between_variance'];total[k,z]=d['total_variance']
    p=OUT/'shadow_readout.npz';np.savez_compressed(p,index=ix,predictions=pred,applied=applied,static_applied=static_applied,
        dynamic_weights=q,within_variance=within,between_variance=between,total_variance=total)
    write(OUT/'run_review.json',dict(status='shadow_recorded',protocol_sha256=sha(lock),arrays_sha256=sha(p),source_sha256=sha(__file__),
        models=['old_weights','static_group_balanced','dynamic_group_balanced'],maximum_old_readout_error_K=max_old,disabled_parity_exact=True))
    print('GROUP_READOUT_SHADOW_RECORDED',len(ix),'origins; no learner or action change')


if __name__=='__main__':main()

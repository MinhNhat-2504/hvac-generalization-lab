"""Audit local valve branches, deduplicate commands and test frozen OOF models."""
import json
import numpy as np
from run_round2_local_valves import OUT,PARENT,MODELS,REPO,ROOT,sha,write,verify_plan
from round2_local_valves import BRANCHES,REQUESTS,local_action,aliases,public_features
from round2_grouped_reheat import predict

def main():
    plan=verify_plan();frozen=json.loads((MODELS/'verified_review.json').read_text());oldplan=json.loads((MODELS/'protocol.json').read_text())
    for name,digest in oldplan['sources'].items():assert sha(REPO/'reports/scripts'/name)==digest
    states=[];cases=[];hashes={};parts=[];diagnostics=[];total_branches=0;aliases_count=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=json.loads(path.read_text());hashes[key]=sha(path)
        assert sha(PARENT/(key+'.json'))==plan['parent_cases'][key]
        old=json.loads((PARENT/(key+'.json')).read_text())
        assert d['status']=='complete_exact_prefix' and d['protocol_sha256']==sha(OUT/'protocol.json') and d['steps']==882
        assert d['public_prefix']==old['public_prefix'] and d['public_metadata']==old['public_metadata'] and d['vavs']==old['vavs'] and d['unselected_windows']==old['unselected_windows']
        assert len(d['states'])==len(old['states'])
        cases.append(dict(case=key,states=len(d['states']),absent_windows=d['unselected_windows']))
        for s,os in zip(d['states'],old['states']):
            for name in ('window','index','target','vav','valve_index','public_origin'):assert s[name]==os[name]
            ref=s['branches'][0];oldref=os['branches'][0];total_branches+=len(s['branches'])
            for name in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry','initial_fingerprint','initial_rng_sha256'):assert ref[name]==oldref[name]
            assert tuple(b['name'] for b in s['branches'])==BRANCHES
            alias=aliases(s['branches']);byname={b['name']:b for b in s['branches']}
            unique=[];branch_diag=[];vav=s['vav'];target=s['target'];valve=s['valve_index'];reference={k:np.asarray(v) for k,v in ref['action'].items()}
            for b in s['branches']:
                assert b['initial_fingerprint']==ref['initial_fingerprint'] and b['initial_rng_sha256']==ref['initial_rng_sha256']
                expected,fraction,_=local_action(reference,valve,b['name'])
                assert abs(b['valve_fraction']-fraction)<=3e-8 and abs(b['delta_fraction'])<=.1000001
                for name in reference:
                    observed=np.asarray(b['action'][name]);np.testing.assert_allclose(observed,expected[name],atol=6e-8,rtol=0)
                    mask=np.ones(observed.shape,bool)
                    if name=='continuous_action':mask[valve]=False
                    np.testing.assert_array_equal(observed[mask],reference[name][mask])
                if alias[b['name']] is not None:
                    aliases_count+=1;other=byname[alias[b['name']]]
                    for name in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry'):assert b[name]==other[name]
                if b['name'] in ('sham','zero'):assert alias[b['name']]=='reference'
                actual=np.asarray(b['private_physical_temperature_K']);seen=np.asarray(b['public_received_temperature_K'])
                assert actual.shape==seen.shape==(7,len(d['vavs'])) and np.isfinite(actual).all() and np.isfinite(seen).all()
                np.testing.assert_array_equal(seen[0],np.asarray(ref['public_received_temperature_K'])[0])
                for j,row in enumerate(b['rows']):assert row[0]==ref['rows'][j][0] and row[5]==ref['rows'][j][5] and row[0]==ref['rows'][0][0]+300*j
                flow=[];sat=[];water=[];coil=[]
                for t,rt in zip(b['private_telemetry'],ref['private_telemetry']):
                    assert t.keys()==rt.keys() and abs(t[vav]['valve_fraction']-b['valve_fraction'])<=1e-7
                    flow.append(max(abs(t[v]['flow_m3s']-rt[v]['flow_m3s']) for v in t));sat.append(max(abs(t[v]['sat_K']-rt[v]['sat_K']) for v in t))
                    water.append(abs(t[vav]['entering_water_K']-rt[vav]['entering_water_K']));coil.append(t[vav]['heat_W']-rt[vav]['heat_W'])
                effect=actual-np.asarray(ref['private_physical_temperature_K']);public=seen-np.asarray(ref['public_received_temperature_K'])
                branch_diag.append(dict(name=b['name'],requested_delta=REQUESTS[b['name']],actual_delta=b['delta_fraction'],actual_fraction=b['valve_fraction'],alias_of=alias[b['name']],
                    first_step_isolated=bool(flow[0]<=1e-12 and sat[0]<=1e-10 and water[0]<=1e-10),flow_drift=flow,sat_drift_K=sat,water_drift_K=water,target_coil_change_W=coil,
                    physical_target_effect_K=effect[:6,target].tolist(),public_target_effect_K=public[1:7,target].tolist(),sensor_physical_max_gap_K=float(np.max(abs(public[1:7]-effect[:6])))))
                # Features are constructed only from public origin/prefix and
                # delivered command. Private diagnostics never enter this part.
                if alias[b['name']] is None and abs(b['delta_fraction'])>1e-12:
                    unique.append(b['name']);x=public_features(s,d['public_prefix'],b)
                    assert np.isfinite(x).all() and x.shape==(6,12)
                    parts.append(dict(x=x,y=public[1:7,target],case=np.full(6,key),building=np.full(6,item['building']),climate=np.full(6,item['weather'].split('_')[0]),window=np.full(6,s['window']),origin=np.full(6,s['index']),arm=np.full(6,b['name']),requested_delta=np.full(6,REQUESTS[b['name']]),actual_delta=np.full(6,b['delta_fraction']),label_available_after_minutes=x[:,9]+5))
            diagnostics.append(dict(case=key,origin=s['index'],window=s['window'],branches=branch_diag))
            states.append(dict(case=key,building=item['building'],origin=s['index'],window=s['window'],reference_valve=ref['valve_fraction'],branches=len(s['branches']),unique_nonzero_arms=unique,command_aliases=alias))
    assert len(cases)==18 and len(states)==29 and all(s['unique_nonzero_arms'] for s in states)
    a={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    pred={'zero':np.zeros(len(a['y'])),'linear':np.zeros(len(a['y'])),'saturating':np.zeros(len(a['y']))}
    for fold in frozen['folds']:
        mask=a['building']==fold['test'];assert fold['test'] not in fold['train']
        for name,m in fold['models'].items():
            model={k:np.asarray(v) if k in ('weights','scales') else v for k,v in m.items()};pred[name][mask]=predict(model,a['x'][mask])
    def scores(mask):
        buildings=sorted(set(a['building'][mask]));out=dict(rows=int(mask.sum()),states=len(set(zip(a['case'][mask],a['origin'][mask]))),buildings=len(buildings),mae={},checkpoint_balanced_mae={})
        for name,value in pred.items():
            err=abs(value-a['y']);out['mae'][name]=float(np.mean([np.mean(err[mask&(a['building']==b)]) for b in buildings])) if buildings else None
            means=[]
            for b in buildings:
                keys=set(zip(a['case'][mask&(a['building']==b)],a['origin'][mask&(a['building']==b)]))
                means.append(np.mean([np.mean(err[mask&(a['case']==c)&(a['origin']==i)]) for c,i in keys]))
            out['checkpoint_balanced_mae'][name]=float(np.mean(means)) if means else None
        return out
    allrows=np.ones(len(a['y']),bool);scores_by={'overall':scores(allrows)}
    for field in ('building','window','climate'):
        for value in sorted(set(a[field])):scores_by[field+':'+value]=scores(a[field]==value)
    for h in (5,10,15,20,25,30):scores_by['horizon:'+str(h)]=scores(a['x'][:,9]==h)
    for sign in (-1,1):scores_by['direction:'+str(sign)]=scores(a['actual_delta']*sign>0)
    for step in (.01,.025,.05,.1):scores_by['request:'+str(step)]=scores(abs(abs(a['requested_delta'])-step)<1e-12)
    main=scores_by['overall']['mae'];gates=dict(overall_10pct=main['saturating']<=.90*min(main['zero'],main['linear']),all_states_nonzero_support=all(s['unique_nonzero_arms'] for s in states))
    for key in [*['building:'+b for b in oldplan['buildings']],'window:arrival','window:unoccupied','climate:phoenix']:
        m=scores_by[key]['mae'];gates[key]=m['saturating']<=1.05*min(m['zero'],m['linear'])
    scores_states=[]
    for s in states:scores_states.append(dict(case=s['case'],origin=s['origin'],window=s['window'],scores=scores((a['case']==s['case'])&(a['origin']==s['origin']))))
    np.savez_compressed(OUT/'public_local_predictions.npz',**a,**{'prediction_'+k:v for k,v in pred.items()})
    write(OUT/'private_branch_audit.json',dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),states=diagnostics))
    summary=dict(cases=18,states=len(states),missing_windows=36-len(states),native_prefix_steps=18*882,branch_steps=total_branches*7,requested_branches=total_branches,command_alias_branches=aliases_count,unique_nonzero_doses=len(a['y'])//6,public_rows=len(a['y']),all_first_steps_isolated=all(b['first_step_isolated'] for s in diagnostics for b in s['branches']))
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=hashes,summary=summary,cases=cases,states=states,state_scores=scores_states,scores=scores_by,gates=gates,passed=all(gates.values()),
        public_predictions_sha256=sha(OUT/'public_local_predictions.npz'),private_audit_sha256=sha(OUT/'private_branch_audit.json'),restrictions=plan['restrictions'])
    write(OUT/'verified_review.json',result)
    lines=['# Small signed reheat-valve response experiment','',plan['restrictions'],'',str(summary),'',f"Frozen predictive qualification: {result['passed']}",'','| Group | Rows | States | Zero MAE K | Linear MAE K | Saturating MAE K |','|---|---:|---:|---:|---:|---:|']
    for key,s in scores_by.items():lines.append('| '+key+f' | {s["rows"]} | {s["states"]} | '+' | '.join('--' if s['mae'][n] is None else f'{s["mae"][n]:.6f}' for n in pred)+' |')
    lines+=['',str(gates),'','Actual commands deduplicated before evaluation, never by outcomes. Reference/sham/zero and all boundary aliases reproduce exactly. Every native prefix/public state and seven-step reference reproduces the parent collection. Frozen excluded-building models only; no fitting, background change or controller export. Private telemetry remains separate from public learning features.']
    (REPO/'reports/ROUND2_LOCAL_VALVE_RESPONSE_20261203.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('LOCAL_VALVE_REVIEW_COMPLETE',json.dumps(dict(summary=summary,passed=result['passed'],scores=scores_by['overall'],gates=gates)),flush=True)

if __name__=='__main__':main()

"""Audit fresh state branches, then score the already frozen deployment model."""
import csv
import json
import numpy as np
from run_round2_deployment_gate import OUT,ROOT,REPO,SCENARIOS,WINDOWS,window,read,verify,sha,write
from round2_local_valves import BRANCHES,aliases,local_action,public_features
from round2_reheat_ladder import select_region
from round2_deployment_gate import predict


def main():
    plan=verify();bundle=read(OUT/'model.json');parts=[];cases=[];inputs={};branches=alias_count=isolated=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=read(path);inputs[key]=sha(path)
        assert d['status']=='complete_exact_prefix' and d['protocol_sha256']==sha(OUT/'protocol.json') and d['steps']==len(d['public_prefix'])==1458
        assert sha(ROOT/SCENARIOS/item['building']/item['weather']/'config.gin')==item['config_sha256']
        refmeta=read(OUT/(key+'.reference.json'));scalar=ROOT/'results/training'/(key+'__V12.csv');assert sha(scalar)==refmeta['scalar_sha256']==d['case']['scalar_sha256']
        with scalar.open() as f:rows=[[float(r[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for r in csv.DictReader(f)]
        assert len(rows)==1458 and all(rows[i][0]-rows[i-1][0]==300 for i in range(1,len(rows)))
        assert np.isfinite(rows).all()
        for r in rows:assert abs(-r[1]-sum(r[2:5]))<=1e-7+1e-5*abs(r[1])
        selected={}
        for i,r in enumerate(d['public_prefix']):
            assert r['index']==i
            if i:assert r['received_temperature_K']==d['public_prefix'][i-1]['next_received_temperature_K']
            target=select_region(r['raw'],bool(r['pump_on']),d['vavs'])
            for w in window(i,r['headcount']):
                if w not in selected and target is not None:selected[w]=(i,target)
        assert d['unselected_windows']==[n for n,_,_ in WINDOWS if n not in selected] and len(d['states'])==len(selected)
        cases.append(dict(case=key,states=len(selected),absent_windows=d['unselected_windows']))
        for s in d['states']:
            assert selected[s['window']]==(s['index'],s['target']) and tuple(b['name'] for b in s['branches'])==BRANCHES
            ref=s['branches'][0];assert ref['rows'][0]==rows[s['index']]
            reference={k:np.array(v) for k,v in ref['action'].items()};alias=aliases(s['branches']);byname={b['name']:b for b in s['branches']}
            for b in s['branches']:
                branches+=1
                assert b['initial_fingerprint']==ref['initial_fingerprint'] and b['initial_rng_sha256']==ref['initial_rng_sha256']
                expected,fraction,delta=local_action(reference,s['valve_index'],b['name'])
                assert abs(fraction-b['valve_fraction'])<1e-7 and abs(delta-b['delta_fraction'])<1e-7
                for n in reference:
                    arr=np.array(b['action'][n]);np.testing.assert_allclose(arr,expected[n],rtol=0,atol=6e-8)
                    mask=np.ones(arr.shape,bool)
                    if n=='continuous_action':mask[s['valve_index']]=False
                    np.testing.assert_array_equal(arr[mask],reference[n][mask])
                for field in ('private_physical_temperature_K','public_received_temperature_K'):
                    assert np.shape(b[field])==(7,len(d['vavs'])) and np.isfinite(b[field]).all()
                np.testing.assert_array_equal(b['public_received_temperature_K'][0],ref['public_received_temperature_K'][0])
                for t,rt in zip(b['private_telemetry'],ref['private_telemetry']):assert abs(t[s['vav']]['valve_fraction']-b['valve_fraction'])<1e-7
                t=b['private_telemetry'][0];rt=ref['private_telemetry'][0]
                isolation=all(abs(t[v]['flow_m3s']-rt[v]['flow_m3s'])<=1e-12 and abs(t[v]['sat_K']-rt[v]['sat_K'])<=1e-10 for v in t) and abs(t[s['vav']]['entering_water_K']-rt[s['vav']]['entering_water_K'])<=1e-10
                isolated+=int(isolation);assert isolation, 'First-step actuator isolation failed'
                assert all(a[0]==r[0] and a[5]==r[5] for a,r in zip(b['rows'],ref['rows']))
                if alias[b['name']] is not None:
                    alias_count+=1
                    for field in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry'):assert b[field]==byname[alias[b['name']]][field]
                if b['name'] in ('sham','zero'):assert alias[b['name']]=='reference'
                if alias[b['name']] is None and abs(b['delta_fraction'])>1e-12:
                    x=public_features(s,d['public_prefix'],b);y=np.array(b['public_received_temperature_K'])[1:7,s['target']]-np.array(ref['public_received_temperature_K'])[1:7,s['target']]
                    parts.append(dict(x=x,y=y,case=np.full(6,key),building=np.full(6,item['building']),window=np.full(6,s['window']),climate=np.full(6,item['weather'].split('_')[0]),origin=np.full(6,s['index']),arm=np.full(6,b['name'])))
    assert parts, 'No eligible support; retain cohort as insufficient'
    a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};scores,pred=predict(bundle,a['x']);ids=np.array([f'{c}@{o}@{b}' for c,o,b in zip(a['case'],a['origin'],a['arm'])])
    states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);metrics={};balanced={};confusions={}
    groups={'overall':np.ones(len(ids),bool)}
    for field in ('building','window','climate'):
        for v in sorted(set(a[field])):groups[field+':'+v]=a[field]==v
    for group,mask in groups.items():
        buildings=sorted(set(a['building'][mask]));mae={};balanced[group]={}
        for n,p in pred.items():
            e=abs(p-a['y']);mae[n]=float(np.mean([e[mask&(a['building']==b)].mean() for b in buildings]))
            balanced[group][n]=float(np.mean([np.mean([e[mask&(states==s)].mean() for s in sorted(set(states[mask&(a['building']==b)]))]) for b in buildings]))
        metrics[group]=dict(rows=int(mask.sum()),buildings=len(buildings),mae=mae)
    active_states=set();active_buildings=set()
    for n,p in scores.items():
        cm=dict(tp=0,fp=0,tn=0,fn=0)
        for key in sorted(set(ids)):
            mask=ids==key;label=max(abs(a['y'][mask]))>1e-4;positive=p[mask][0]>=.5
            assert np.max(p[mask])-np.min(p[mask])<1e-12
            if label:active_states.add(states[mask][0]);active_buildings.add(a['building'][mask][0])
            cm['tp' if label and positive else 'fn' if label else 'fp' if positive else 'tn']+=1
        active=cm['tp']+cm['fn'];flat=cm['tn']+cm['fp']
        confusions[n]=dict(counts=cm,recall=cm['tp']/active if active else None,specificity=cm['tn']/flat if flat else None)
    cm=confusions['primary'];count=cm['counts'];best=lambda r:min(v for n,v in r['mae'].items() if n!='primary')
    gates=dict(overall_10pct=best(metrics['overall'])>0 and metrics['overall']['mae']['primary']<=.9*best(metrics['overall']),
        coverage=count['tp']+count['fn']>=3 and count['tn']+count['fp']>=10 and metrics['overall']['buildings']>=3 and set(a['window'])=={'arrival','unoccupied'},
        active_state_coverage=len(active_states)>=3 and len(active_buildings)>=2,
        recall=cm['recall'] is not None and cm['recall']>=.8,specificity=cm['specificity'] is not None and cm['specificity']>=.8)
    for group,m in metrics.items():
        if group.startswith(('building:','window:')) or group=='climate:phoenix':gates[group]=m['mae']['primary']<=1.05*best(m)
    np.savez_compressed(OUT/'predictions.npz',**a,**{'score_'+n:v for n,v in scores.items()},**{'prediction_'+n:v for n,v in pred.items()})
    r=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'model.json'),cohort_sha256=sha(OUT/'cohort.json'),inputs=inputs,
        cases=cases,summary=dict(cases=len(cases),checkpoints=sum(c['states'] for c in cases),missing_windows=sum(len(c['absent_windows']) for c in cases),unique_doses=len(set(ids)),rows=len(ids),requested_branches=branches,aliases=alias_count,isolated_first_steps=isolated,active_states=sorted(active_states),active_buildings=sorted(active_buildings)),
        metrics=metrics,checkpoint_balanced=balanced,confusions=confusions,gates=gates,passed=all(gates.values()),predictions_sha256=sha(OUT/'predictions.npz'),scope=plan['scope'])
    write(OUT/'verified_review.json',r)
    print('FRESH_DEPLOYMENT_REVIEW',json.dumps(dict(summary=r['summary'],metrics=metrics['overall'],confusions=confusions,gates=gates,passed=r['passed'])),flush=True)

if __name__=='__main__':main()

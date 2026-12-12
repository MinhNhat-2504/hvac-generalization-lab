"""New-state branch integrity and fixed hurdle-model evaluation."""
import json
import numpy as np
from run_round2_bounded_gate import OUT,TRAIN,OLD,REPO,ROOT,WINDOWS,window,verify_plan,sha,write
from round2_reheat_ladder import select_region
from round2_local_valves import BRANCHES,REQUESTS,aliases,local_action,public_features
from round2_bounded_gate import predict_model
from round2_grouped_reheat import predict

def main():
    plan=verify_plan();models=json.loads((OUT/'models.json').read_text())['models'];old=json.loads((OLD/'verified_review.json').read_text());parts=[];cases=[];states=[];hashes={};branch_count=alias_count=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=json.loads(path.read_text());hashes[key]=sha(path)
        assert d['status']=='complete_exact_prefix' and d['protocol_sha256']==sha(OUT/'protocol.json') and d['steps']==len(d['public_prefix'])==1458
        assert sha(ROOT/'smart_buildings/training_scenarios'/item['building']/item['weather']/'config.gin')==item['config_sha256']
        assert sha(ROOT/'results/training'/(key+'__V12.csv'))==item['scalar_sha256']
        found={}
        for i,row in enumerate(d['public_prefix']):
            assert row['index']==i
            if i:assert row['received_temperature_K']==d['public_prefix'][i-1]['next_received_temperature_K']
            target=select_region(row['raw'],bool(row['pump_on']),d['vavs'])
            for name in window(i,row['headcount']):
                if name not in found and target is not None:found[name]=(i,target)
        assert d['unselected_windows']==[n for n,_,_ in WINDOWS if n not in found] and len(d['states'])==len(found)
        cases.append(dict(case=key,states=len(found),absent_windows=d['unselected_windows']))
        for s in d['states']:
            assert found[s['window']]==(s['index'],s['target']) and s['index']>=1296
            assert tuple(b['name'] for b in s['branches'])==BRANCHES
            ref=s['branches'][0];reference={k:np.array(v) for k,v in ref['action'].items()};alias=aliases(s['branches']);byname={b['name']:b for b in s['branches']};unique=0
            for b in s['branches']:
                branch_count+=1;assert b['initial_fingerprint']==ref['initial_fingerprint'] and b['initial_rng_sha256']==ref['initial_rng_sha256']
                expected,_,_=local_action(reference,s['valve_index'],b['name'])
                for n in reference:
                    a=np.array(b['action'][n]);np.testing.assert_allclose(a,expected[n],atol=6e-8,rtol=0);mask=np.ones(a.shape,bool)
                    if n=='continuous_action':mask[s['valve_index']]=False
                    np.testing.assert_array_equal(a[mask],reference[n][mask])
                for t,rt in zip(b['private_telemetry'],ref['private_telemetry']):assert abs(t[s['vav']]['valve_fraction']-b['valve_fraction'])<=1e-7
                assert np.shape(b['public_received_temperature_K'])==np.shape(b['private_physical_temperature_K'])==(7,len(d['vavs']))
                assert all(r[0]==rr[0] and r[5]==rr[5] for r,rr in zip(b['rows'],ref['rows']))
                if alias[b['name']] is not None:
                    alias_count+=1
                    for n in ('action','private_physical_temperature_K','public_received_temperature_K','rows','private_telemetry'):assert b[n]==byname[alias[b['name']]][n]
                if b['name'] in ('sham','zero'):assert alias[b['name']]=='reference'
                if alias[b['name']] is None and abs(b['delta_fraction'])>1e-12:
                    unique+=1;x=public_features(s,d['public_prefix'],b);y=np.asarray(b['public_received_temperature_K'])[1:7,s['target']]-np.asarray(ref['public_received_temperature_K'])[1:7,s['target']]
                    assert np.isfinite(x).all() and np.isfinite(y).all()
                    parts.append(dict(x=x,y=y,case=np.full(6,key),building=np.full(6,item['building']),window=np.full(6,s['window']),climate=np.full(6,item['weather'].split('_')[0]),origin=np.full(6,s['index']),arm=np.full(6,b['name'])))
            states.append(dict(case=key,origin=s['index'],window=s['window'],unique_doses=unique))
    if not parts:raise ValueError('No test support; preserve absent cases')
    a={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};x=a['x'];y=a['y'];ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);names=('zero','old_linear','old_saturating','ungated','gated');pred={n:np.zeros(len(y)) for n in names};prob=np.zeros(len(y))
    for building,model in models.items():
        mask=a['building']==building
        if not np.any(mask):continue
        prob[mask],pred['gated'][mask],pred['ungated'][mask]=predict_model(model,x[mask])
        fold=next(f for f in old['folds'] if f['test']==building)
        for n,m in fold['models'].items():
            m={k:np.asarray(v) if k in ('weights','scales') else v for k,v in m.items()};pred['old_'+n][mask]=predict(m,x[mask])
    def score(mask):return dict(rows=int(mask.sum()),buildings=len(set(a['building'][mask])),mae={n:float(np.mean([np.mean(abs(v[mask&(a['building']==b)]-y[mask&(a['building']==b)])) for b in sorted(set(a['building'][mask]))])) for n,v in pred.items()})
    scores={'overall':score(np.ones(len(y),bool))}
    for field in ('building','window','climate'):
        for value in sorted(set(a[field])):scores[field+':'+value]=score(a[field]==value)
    confusion=dict(tp=0,fp=0,tn=0,fn=0)
    for id in sorted(set(ids)):
        mask=ids==id;label=np.max(abs(y[mask]))>1e-4;positive=prob[mask][0]>=.5
        assert np.max(prob[mask])-np.min(prob[mask])<1e-12
        confusion['tp' if label and positive else 'fn' if label else 'fp' if positive else 'tn']+=1
    active=confusion['tp']+confusion['fn'];flat=confusion['tn']+confusion['fp'];recall=confusion['tp']/active if active else None;specificity=confusion['tn']/flat if flat else None
    best=lambda s:min(s['mae'][n] for n in names if n!='gated')
    gates=dict(overall_10pct=scores['overall']['mae']['gated']<=.9*best(scores['overall']),coverage=active>=3 and flat>=10 and scores['overall']['buildings']>=3 and set(a['window'])=={'arrival','unoccupied'},active_recall=recall is not None and recall>=.8,flat_specificity=specificity is not None and specificity>=.8)
    for key,s in scores.items():
        if key.startswith('building:') or key.startswith('window:') or key=='climate:phoenix':gates[key]=s['mae']['gated']<=1.05*best(s)
    np.savez_compressed(OUT/'test_predictions.npz',**a,probability=prob,**{'prediction_'+n:v for n,v in pred.items()})
    r=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),models_sha256=sha(OUT/'models.json'),inputs=hashes,cases=cases,states=states,summary=dict(cases=6,states=len(states),missing_windows=12-len(states),branches=branch_count,aliases=alias_count,unique_doses=len(set(ids)),rows=len(y)),scores=scores,confusion=confusion,active_recall=recall,flat_specificity=specificity,gates=gates,passed=all(gates.values()),predictions_sha256=sha(OUT/'test_predictions.npz'),scope=plan['scope'])
    write(OUT/'verified_review.json',r)
    lines=['# Public response gate: next-day state test','',plan['scope'],'',str(r['summary']),'',f'Qualification: {r["passed"]}; confusion={confusion}; recall={recall}; specificity={specificity}.','','| Group | Zero | Old linear | Old saturation | Ungated | Gated |','|---|---:|---:|---:|---:|---:|']
    for key,s in scores.items():lines.append('| '+key+' | '+' | '.join(f'{s["mae"][n]:.6f}' for n in names)+' |')
    lines+=['',str(gates),'','Models frozen before collection; no test-label fitting, background change, new-building confirmation or controller export.']
    (REPO/'reports/ROUND2_BOUNDED_GATE_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('BOUNDED_CORE_INTEGRITY_COMPLETE',json.dumps(dict(summary=r['summary'],confusion=confusion,recall=recall,specificity=specificity,passed=r['passed'],scores=scores['overall'],gates=gates)),flush=True)

def finalize():
    from run_round2_bounded_gate import REFERENCE
    from round2_bounded_gate import probabilities
    from round2_response_gate import predict_model as reference_predict
    r=json.loads((OUT/'verified_review.json').read_text());write(OUT/'core_integrity_review.json',r)
    with np.load(OUT/'test_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    models=json.loads((OUT/'models.json').read_text())['models'];reference=json.loads((REFERENCE/'models.json').read_text())['models']
    bounded=np.zeros(len(a['y']));refscore=np.zeros(len(a['y']));refgate=np.zeros(len(a['y']))
    for b,model in models.items():
        mask=a['building']==b
        if not np.any(mask):continue
        bounded[mask],_=probabilities(model,a['x'][mask]);refscore[mask],refgate[mask],amp=reference_predict(reference[b],a['x'][mask])
        np.testing.assert_array_equal(amp,a['prediction_ungated'][mask])
    a['probability_bounded_logit']=bounded;a['probability_reference_gate']=refscore;a['prediction_reference_gate']=refgate;a['prediction_bounded_logit']=np.where(bounded>=.5,a['prediction_ungated'],0.)
    names=('zero','old_linear','old_saturating','ungated','reference_gate','bounded_logit','gated');ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);scores={};balanced={}
    for key in r['scores']:
        mask=np.ones(len(ids),bool) if key=='overall' else a[key.split(':')[0]]==key.split(':')[1];buildings=sorted(set(a['building'][mask]));mae={};balanced[key]={}
        for n in names:
            error=abs(a['prediction_'+n]-a['y']);mae[n]=float(np.mean([np.mean(error[mask&(a['building']==b)]) for b in buildings]));per=[]
            for b in buildings:
                states=set(zip(a['case'][mask&(a['building']==b)],a['origin'][mask&(a['building']==b)]));per.append(np.mean([np.mean(error[mask&(a['case']==c)&(a['origin']==i)]) for c,i in states]))
            balanced[key][n]=float(np.mean(per))
        scores[key]=dict(rows=int(mask.sum()),buildings=len(buildings),mae=mae)
    confusions={};variant_gates={}
    for variant,pfield in (('reference_gate','probability_reference_gate'),('bounded_logit','probability_bounded_logit'),('gated','probability')):
        cm=dict(tp=0,fp=0,tn=0,fn=0)
        for key in sorted(set(ids)):
            mask=ids==key;active=max(abs(a['y'][mask]))>1e-4;positive=a[pfield][mask][0]>=.5
            assert max(a[pfield][mask])-min(a[pfield][mask])<1e-12
            cm['tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn']+=1
        active=cm['tp']+cm['fn'];flat=cm['tn']+cm['fp'];recall=cm['tp']/active if active else None;spec=cm['tn']/flat if flat else None
        confusions[variant]=dict(counts=cm,active_recall=recall,flat_specificity=spec)
        comparators=[n for n in names if n!=variant];best=lambda row:min(row['mae'][n] for n in comparators)
        gates=dict(overall_10pct=best(scores['overall'])>1e-12 and scores['overall']['mae'][variant]<=.9*best(scores['overall']),coverage=active>=3 and flat>=10 and scores['overall']['buildings']>=3 and set(a['window'])=={'arrival','unoccupied'},active_recall=recall is not None and recall>=.8,flat_specificity=spec is not None and spec>=.8)
        for key,row in scores.items():
            if key.startswith('building:') or key.startswith('window:') or key=='climate:phoenix':gates[key]=row['mae'][variant]<=1.05*best(row)
        variant_gates[variant]=dict(checks=gates,passed=all(gates.values()))
    np.savez_compressed(OUT/'test_predictions.npz',**a)
    r.update(scores=scores,checkpoint_balanced_scores=balanced,confusions=confusions,gates=variant_gates['gated']['checks'],passed=variant_gates['gated']['passed'],variant_gates=variant_gates,predictions_sha256=sha(OUT/'test_predictions.npz'),primary='gated: bounded distinct-state nonlinear vote; no test-driven primary switching')
    write(OUT/'verified_review.json',r)
    lines=['# Bounded history and nonlinear response gate','',r['scope'],'',r['primary'],'',str(r['summary']),'',f"Primary qualification: {r['passed']}",'','| Group | Zero | Old linear | Old saturation | Ungated | Previous gate | Bounded logistic | Nonlinear primary |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,row in scores.items():lines.append('| '+key+' | '+' | '.join(f'{row["mae"][n]:.6f}' for n in names)+' |')
    lines+=['',json.dumps(confusions,indent=2),'',json.dumps(variant_gates,indent=2),'','All variants use exactly the SAME previously frozen amplitude. Models locked before new1458-step labels; no new test fitting, primary switching, background/control change or notebook export. New states on exposed buildings are not independent unseen-building confirmation.']
    (REPO/'reports/ROUND2_BOUNDED_GATE_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('BOUNDED_GATE_FINAL_REVIEW',json.dumps(dict(summary=r['summary'],scores=scores['overall'],confusions=confusions,passed=r['passed'])),flush=True)

if __name__=='__main__':main();finalize()

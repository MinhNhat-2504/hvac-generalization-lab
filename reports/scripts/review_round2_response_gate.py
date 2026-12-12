"""New-state branch integrity and fixed hurdle-model evaluation."""
import json
import numpy as np
from run_round2_response_gate import OUT,TRAIN,OLD,REPO,ROOT,WINDOWS,window,verify_plan,sha,write
from round2_reheat_ladder import select_region
from round2_local_valves import BRANCHES,REQUESTS,aliases,local_action,public_features
from round2_response_gate import predict_model
from round2_grouped_reheat import predict

def main():
    plan=verify_plan();models=json.loads((OUT/'models.json').read_text())['models'];old=json.loads((OLD/'verified_review.json').read_text());parts=[];cases=[];states=[];hashes={};branch_count=alias_count=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=json.loads(path.read_text());hashes[key]=sha(path)
        assert d['status']=='complete_exact_prefix' and d['protocol_sha256']==sha(OUT/'protocol.json') and d['steps']==len(d['public_prefix'])==1170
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
            assert found[s['window']]==(s['index'],s['target']) and s['index']>=1008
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
    (REPO/'reports/ROUND2_RESPONSE_GATE_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('RESPONSE_GATE_REVIEW_COMPLETE',json.dumps(dict(summary=r['summary'],confusion=confusion,recall=recall,specificity=specificity,passed=r['passed'],scores=scores['overall'],gates=gates)),flush=True)

if __name__=='__main__':main()

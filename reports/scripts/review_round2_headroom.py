"""Reuse full branch-integrity audit; verify all prebranch uncertainty receipts."""
import numpy as np
import review_round2_structural_transfer as old
from round2_public_headroom import envelope,metrics
from run_round2_headroom import OUT,ROOT,REPO,SCENARIOS,verify,read,write,sha
from round2_local_valves import public_features
from round2_structural_response import predict

def main():
    plan=verify();old.OUT=OUT;old.SCENARIOS=SCENARIOS;old.verify=verify
    parts,cases,inputs,branches,aliases,isolated=old.core();model=read(OUT/'model.json');bundle=read(OUT/'comparator.json');receipts={}
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];d=read(OUT/(key+'.json'))
        for s in d['states']:
            path=OUT/(key+f'@{s["index"]}.receipt.json');r=read(path);receipts[path.name]=sha(path)
            assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['prediction_lock_sha256']==sha(OUT/'prediction_lock.json')
            assert r['target']==s['target'] and r['vav']==s['vav'] and r['window']==s['window']
            for arm,b in zip(r['arms'],s['branches']):
                assert arm['name']==b['name'] and arm['action']==b['action'] and arm['valve_fraction']==b['valve_fraction'] and arm['delta_fraction']==b['delta_fraction']
                x=public_features(s,d['public_prefix'],b);np.testing.assert_array_equal(x,arm['public_x'])
                pred,c,score=predict(bundle,x[:1]);assert {n:bool(v[0]) for n,v in pred.items()}==arm['predicted_active']
                assert arm['proxy_contrast']==float(c[0]) and arm['frozen_score']==float(score[0])
                assert arm['headroom_model_sha256']==sha(OUT/'model.json') and arm['public_headroom']==envelope(x[0],model['radius'])
    if not parts:
        write(OUT/'verified_review.json',dict(status='complete_verified_insufficient',passed=False,reason='Noeligibleunique doses',inputs=inputs,receipts=receipts,cases=cases));return
    a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]};rowids=np.array([f'{c}@{i}@{b}' for c,i,b in zip(a['case'],a['origin'],a['arm'])]);keys=sorted(set(rowids));first=np.array([np.flatnonzero(rowids==k)[0] for k in keys]);x=a['x'][first]
    y=np.array([max(abs(a['y'][rowids==k]))>1e-4 for k in keys]);outputs=[envelope(v,model['radius']) for v in x];groups={'overall':np.ones(len(keys),bool)}
    fields={n:a[n][first] for n in ('building','window','climate')};fields['direction']=np.where(x[:,8]>x[:,2],'increase','decrease');fields['state']=np.array([f'{c}@{i}' for c,i in zip(a['case'][first],a['origin'][first])])
    for n,values in fields.items():
        for v in sorted(set(values)):groups[n+':'+v]=values==v
    ms={g:metrics(y[m],[o for o,z in zip(outputs,m) if z]) for g,m in groups.items()}
    o=ms['overall'];active_states=set(fields['state'][y]);active_buildings=set(fields['building'][y])
    ok=lambda v,t:v is not None and v>=t
    gates=dict(set_coverage=ok(o['label_set_coverage'],.95),decisive_coverage=ok(o['decisive_coverage'],.6),selective_accuracy=ok(o['selective_accuracy'],.95),active_decisive_recall=ok(o['active_decisive_recall'],.7),flat_decisive_recall=ok(o['flat_decisive_recall'],.7),support=len(active_states)>=3 and len(active_buildings)>=2 and o['flat']>=10 and len(set(fields['building']))==3 and set(fields['window'])=={'arrival','unoccupied'})
    for g,m in ms.items():
        if g.startswith(('building:','window:')) or g=='climate:phoenix':gates[g+':set_coverage']=ok(m['label_set_coverage'],.95);gates[g+':decisive_coverage']=ok(m['decisive_coverage'],.4)
    controls,_,_=predict(bundle,x);comparators={n:metrics(y,[dict(decision=int(v),possible_active=bool(v),possible_flat=not bool(v)) for v in values]) for n,values in controls.items()}
    np.savez_compressed(OUT/'public_labels.npz',**a,dose_ids=np.array(keys),dose_first=first,active_label=y)
    write(OUT/'verified_review.json',dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(OUT/'model.json'),inputs=inputs,receipts=receipts,cases=cases,
          summary=dict(cases=len(cases),checkpoints=sum(c['states'] for c in cases),missing_windows=sum(len(c['absent_windows']) for c in cases),requested_branches=branches,aliases=aliases,isolated_first_steps=isolated,unique_doses=len(keys)),
          metrics=ms,comparators=comparators,gates=gates,passed=all(gates.values()),outputs=outputs,public_labels_sha256=sha(OUT/'public_labels.npz'),scope=plan['scope']))
    print('HEADROOM_REVIEW',o,'PASS',all(gates.values()),flush=True)
if __name__=='__main__':main()

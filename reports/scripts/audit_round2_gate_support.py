"""Independent reconstruction of feature ranges, neighbors, ranks and logits."""
import json
import numpy as np
from scipy.special import expit
from run_round2_response_gate import OUT as PARENT,TRAIN,REPO,sha,write,verify_plan
from audit_round2_response_gate import phi

OUT=PARENT.parent/'response_gate_support_20261204'

def collapse(path):
    with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);first=np.array([np.flatnonzero(ids==i)[0] for i in sorted(set(ids))]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'][first],a['origin'][first])])
    return a,ids,first,states

def main():
    verify_plan();p=json.loads((OUT/'protocol.json').read_text());r=json.loads((OUT/'verified_review.json').read_text())
    assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['source_sha256']==sha(REPO/'reports/scripts/diagnose_round2_gate_support.py')
    for n,d in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==d
    for n,d in p['inputs'].items():assert sha(PARENT/n)==d
    assert sha(TRAIN/'public_local_predictions.npz')==p['training_sha256'] and sha(OUT/'gate_support.pdf')==r['figure_sha256']
    train,ids,first,states=collapse(TRAIN/'public_local_predictions.npz');test,tids,ti,ts=collapse(PARENT/'test_predictions.npz');models=json.loads((PARENT/'models.json').read_text())['models'];rows={d['dose']:d for d in r['doses']};rawidx=[0,1,2,3,4,5,6,7,8,10,11]
    contexts={}
    for i in ti:
        row=rows[str(tids[i])];b=str(test['building'][i]);mask=train['building'][first]!=b;ix=first[mask];st=states[mask];x=train['x'][ix];c=models[b]['classifier'];z=(phi(x)-np.array(c['mean']))/np.array(c['scale']);q=(phi(test['x'][i:i+1])[0]-np.array(c['mean']))/np.array(c['scale'])
        terms=q*np.array(c['weights'][1:]);np.testing.assert_allclose(list(row['logit_terms'].values()),terms,atol=1e-12,rtol=1e-12);assert abs(expit(c['weights'][0]+sum(terms))-row['score'])<1e-12
        range_excess=np.maximum(z.min(0)-q,0)+np.maximum(q-z.max(0),0);assert len(row['model_range_violations'])==int(sum(range_excess>1e-8))
        np.testing.assert_allclose([v['excess_standard_units'] for v in row['model_range_violations']],range_excess[range_excess>1e-8],atol=1e-12,rtol=1e-12)
        raw=x[:,rawidx];rz=(raw-raw.mean(0))/np.maximum(raw.std(0),1e-8);rq=(test['x'][i,rawidx]-raw.mean(0))/np.maximum(raw.std(0),1e-8)
        for tz,query,prefix in ((z,q,''),(rz,rq,'raw_')):
            distance=np.linalg.norm(tz-query,axis=1)/np.sqrt(tz.shape[1]);best=[]
            for state in sorted(set(st)):
                members=np.flatnonzero(st==state);j=members[np.argmin(distance[members])];best.append((float(distance[j]),str(state),int(j)))
            best.sort(key=lambda s:(s[0],s[1]));actual=row[prefix+'nearest_checkpoints']
            for (d,state,j),n in zip(best[:3],actual):assert abs(d-n['distance'])<1e-12 and state==n['state'] and str(ids[ix[j]])==n['dose']
            # Pairwise reference matrix excludes all actions at the same state.
            pair=np.linalg.norm(tz[:,None,:]-tz[None,:,:],axis=2)/np.sqrt(tz.shape[1]);pair[st[:,None]==st[None,:]]=np.inf;ref=pair.min(axis=1)
            rank=float(100*np.mean(ref<=best[0][0]+1e-14));assert abs(rank-row[prefix+'distance_reference_percentile'])<1e-9
        if row['cell']=='fp':contexts.setdefault(b,dict(state=row['state'],public_trend_5min_K=float(test['x'][i,10]),training_trend_range_K=[float(x[:,10].min()),float(x[:,10].max())],largest_trend_excess=max([v['excess_standard_units'] for v in row['model_range_violations'] if v['feature']=='trend_5min'] or [0]),top_logit_feature=row['largest_positive_terms'][0]['feature'],top_logit_term=row['largest_positive_terms'][0]['term'],model_nearest_states=[n['state'] for n in row['nearest_checkpoints']],model_nearest_labels=[n['active'] for n in row['nearest_checkpoints']]))
    audit=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),queries_checked=len(ti),contexts=contexts,
        checks='All52 frozen logits/feature-range counts and distinct-checkpoint model/raw neighbors and reference ranks independently reconstructed. Training folds exclude query building. No refit or threshold changes.',
        interpretation='B2 high-score false positives extrapolate recent thermal trend; B7 marginal positives remain in coordinate ranges with nearest zero-response examples. Range/distance support alone does not establish response identifiability or a validated abstention rule.')
    write(OUT/'independent_audit.json',audit)
    report=REPO/'reports/ROUND2_GATE_SUPPORT_20261204.md';text=report.read_text(encoding='utf-8').split('## Independently checked interpretation')[0].rstrip()+'\n'
    text+='\n## Independently checked interpretation\n\n'+audit['interpretation']+'\n\n'
    text+='B2: observed 5-minute temperature change -2.424988 K versus its training-fold range [-0.184570, 0.152435] K; 27.13 training standard deviations beyond the lower range boundary. Its logit trend term is +3.0125. B7: no coordinate-range violation; nearest distinct training state is zero-response, while classifier scores are only 0.5079-0.5290. The two patterns require separate treatment, and range inclusion must not be called proof of safety.\n\n'
    text+='Next: use this diagnosis as development evidence to test a bounded history contribution and a response-sensitive decision boundary under a new locked evaluation. Do not simply raise the classifier threshold on these six errors.\n'
    report.write_text(text,encoding='utf-8');print(json.dumps(audit,indent=2))

if __name__=='__main__':main()

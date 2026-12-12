"""Independent scalar hypothesis, receipts and classification audit."""
import numpy as np
from run_round2_structural_transfer import OUT,ROOT,SCENARIOS,verify,read,write,sha
from round2_bounded_gate import probabilities

def main():
    plan=verify();r=read(OUT/'verified_review.json')
    assert r['protocol_sha256']==sha(OUT/'protocol.json')
    for key,h in r['inputs'].items():assert sha(OUT/(key+'.json'))==h
    for name,h in r['receipts'].items():assert sha(OUT/name)==h
    if r['status']=='complete_verified_insufficient':
        assert not r['passed'];write(OUT/'independent_audit.json',dict(status='complete_verified_insufficient',review_sha256=sha(OUT/'verified_review.json'),reason=r['reason']));return
    assert r['public_labels_sha256']==sha(OUT/'public_labels.npz')
    with np.load(OUT/'public_labels.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    bundle=read(OUT/'comparator.json');ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);keys=sorted(set(ids));np.testing.assert_array_equal(keys,a['dose_ids']);first=np.array([np.flatnonzero(ids==k)[0] for k in keys]);np.testing.assert_array_equal(first,a['dose_first'])
    truth=np.array([max(abs(a['y'][ids==k]))>1e-4 for k in keys]);np.testing.assert_array_equal(truth,a['active_label']);primary=[];linear=[];contrasts=[]
    for i,k in zip(first,keys):
        x=a['x'][i];q,ref,sat,water,pres=x[1:6];v=x[8];gap=max(water-sat,0);cap=min(q*gap,q*max(308.15-sat,0));factor=.1*np.sqrt(pres)*gap
        d=(min(factor*v,cap)-min(factor*ref,cap))/10;primary.append(abs(d)>1e-12);linear.append(abs(factor*(v-ref)/10)>1e-12);contrasts.append(d)
        case=str(a['case'][i]);origin=int(a['origin'][i]);receipt=read(OUT/(case+f'@{origin}.receipt.json'));arm=next(row for row in receipt['arms'] if row['name']==str(a['arm'][i]));assert arm['predicted_active']['primary']==primary[-1]
        np.testing.assert_allclose(arm['proxy_contrast'],d,atol=1e-12,rtol=1e-12)
        trace=read(OUT/(case+'.json'));state=next(s for s in trace['states'] if s['index']==origin);branches={b['name']:b for b in state['branches']};refbranch=branches['reference'];b=branches[str(a['arm'][i])]
        public=np.array(b['public_received_temperature_K'])[1:7,state['target']]-np.array(refbranch['public_received_temperature_K'])[1:7,state['target']]
        np.testing.assert_array_equal(public,a['y'][ids==k]);assert arm['action']==b['action']
    np.testing.assert_allclose(contrasts,a['proxy_contrast'],atol=1e-12,rtol=1e-12)
    x=a['x'][first];score=np.mean([probabilities(m['bounded'],x)[1] for m in bundle['members']],axis=0);np.testing.assert_allclose(score,a['frozen_score'],atol=1e-12,rtol=1e-12)
    preds=dict(primary=np.array(primary),linear=np.array(linear),zero=np.zeros(len(keys),bool),frozen_nearest=score>=.5)
    for n,p in preds.items():np.testing.assert_array_equal(p,a['predicted_'+n])
    labels={f:a[f][first] for f in ('building','window','climate')};labels['direction']=np.where(x[:,8]>x[:,2],'increase','decrease');labels['state']=np.array([f'{c}@{o}' for c,o in zip(a['case'][first],a['origin'][first])])
    def check_metrics(metrics,y):
        for g,vs in metrics.items():
            m=np.ones(len(keys),bool) if g=='overall' else labels[g.split(':')[0]]==g.split(':')[1]
            for n,got in vs.items():
                yy=y[m];pp=preds[n][m];counts={'tp':int(np.count_nonzero(yy&pp)),'fn':int(np.count_nonzero(yy&~pp)),'fp':int(np.count_nonzero(~yy&pp)),'tn':int(np.count_nonzero(~yy&~pp))};assert counts==got['counts']
                assert got['recall']==(None if not yy.any() else counts['tp']/int(sum(yy))) and got['specificity']==(None if yy.all() else counts['tn']/int(sum(~yy)))
                assert got['accuracy']==float(np.mean(yy==pp))
    check_metrics(r['metrics'],truth)
    for h,metrics in r['secondary_horizons'].items():
        yy=np.array([abs(a['y'][(ids==k)&(a['x'][:,9]==int(h))][0])>1e-4 for k in keys]);check_metrics(metrics,yy)
    overall=r['metrics']['overall'];cm=overall['primary'];fr=overall['frozen_nearest'];active_states=set(labels['state'][truth]);active_bs=set(labels['building'][truth])
    gates=dict(recall=cm['recall'] is not None and cm['recall']>=.8,specificity=cm['specificity'] is not None and cm['specificity']>=.8,active_support=len(active_states)>=3 and len(active_bs)>=2,flat_support=sum(~truth)>=10,cohort_support=len(set(labels['building']))==3 and set(labels['window'])=={'arrival','unoccupied'},no_regression_frozen_recall=cm['recall'] is not None and fr['recall'] is not None and cm['recall']>=fr['recall']-.05,no_regression_frozen_specificity=cm['specificity'] is not None and fr['specificity'] is not None and cm['specificity']>=fr['specificity']-.05)
    for group,vs in r['metrics'].items():
        if group.startswith(('building:','window:')) or group=='climate:phoenix':
            for name in ('recall','specificity'):
                rate=vs['primary'][name]
                if rate is not None:gates[group+':'+name]=rate>=.8
    assert gates==r['gates'] and all(gates.values())==r['passed']
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),doses=len(keys),receipts=len(r['receipts']),checks='Immutableprotocol/cohort/locks; independent scalarfixedhypothesis versusprebranchreceipts; exactpubliclabels; frozencomparatorvotes; allprimary/6secondaryhorizonconfusions/gates. Corebranchintegrity separately verifies fullnative/sham/RNG/valvedelivery/firststepisolation. No fit orphysicalfeatureinput.'))
    print('STRUCTURAL_TRANSFER_INDEPENDENT_AUDIT_PASS',len(keys),flush=True)

if __name__=='__main__':main()

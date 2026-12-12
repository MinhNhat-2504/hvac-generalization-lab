"""Independent frozen-proxy contrasts and input-only SVD projection audit."""
import numpy as np
from analyze_round2_response_design import OUT,HISTORY,ARRIVAL,PARENT,REPO,read,write,sha,OLD

def bank(raw,valve,shapes):
    q,ref,supply,water,p=raw;gap=max(water-supply,0)
    return np.array([min(alpha*valve*np.sqrt(p)*gap,q*gap,q*max(cap-supply,0))/10 for alpha,cap in shapes])

def main():
    p=read(OUT/'protocol.json');r=read(OUT/'verified_review.json');assert sha(OUT/'protocol.json')==r['protocol_sha256']
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in p['inputs'].items():assert sha(REPO/n)==h
    shapes=[(alpha,cap) for alpha in (.003,.01,.03,.1,.3,1.,3.) for cap in (303.15,308.15,313.15)];np.testing.assert_array_equal(shapes,r['old_shapes'])
    source=read(ARRIVAL/'verified_review.json');old_doses={v['dose']:v for v in source['doses']};hist=read(HISTORY/'verified_review.json');rows={v['dose']:v for v in r['doses']};assert set(rows)==set(old_doses)
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])])
    for key,d in rows.items():
        ix=ids==key;x=a['x'][ix][0];raw=x[[1,2,3,4,5]];np.testing.assert_array_equal(raw,d['raw']);assert d['candidate']==x[8] and d['reference']==x[2]
        change=bank(raw,x[8],shapes)-bank(raw,x[2],shapes);np.testing.assert_allclose(change,d['proxy_contrasts'],atol=1e-12,rtol=1e-12);np.testing.assert_array_equal(abs(change)>1e-12,d['proxy_nonzero'])
        assert d['observed_active']==(max(abs(a['y'][ix]))>1e-4)
        for n in ('state','building','window','direction','delta'):assert d[n]==old_doses[key][n]
    maxerr=0.
    for key,rec in r['states'].items():
        ds=[v for v in r['doses'] if v['state']==key];assert rec['doses']==[v['dose'] for v in ds]
        matching=[i for i in range(21) if all(d['observed_active']==d['proxy_nonzero'][i] for d in ds)];assert matching==rec['matching_member_indices'] and len(matching)==rec['matching_members']
        assert rec['observed_active_doses']==sum(d['observed_active'] for d in ds)
        raw=ds[0]['raw'];q,_,sat,water,pres=raw;gap=max(water-sat,0);threshold=[min(q*gap,q*max(cap-sat,0))/(alpha*np.sqrt(pres)*gap) for alpha,cap in shapes]
        np.testing.assert_allclose(threshold,rec['effective_proxy_thresholds'],atol=1e-12,rtol=1e-12)
        past=np.array(hist['records'][key]['past37']);heat=np.array([bank(row[1:6],row[2],shapes) for row in past]);dheat=np.diff(heat,axis=0);columns=np.column_stack([np.diff(past[:,j]) for j in (1,3,4,5,6,7,8,9,10)]);scale=np.maximum(columns.std(0),1e-8);z=np.column_stack([np.ones(36),(columns-columns.mean(0))/scale])
        u,s,vt=np.linalg.svd(z,full_matrices=False);keep=s>s[0]*1e-10;res=dheat-u[:,keep]@(u[:,keep].T@dheat);got=rec['input_support'];res_saved=dheat-z@np.array(got['projection_coefficients']);err=float(np.max(abs(res-res_saved)));maxerr=max(maxerr,err);assert err<1e-10
        energy=np.einsum('ij,ij->j',dheat,dheat);remaining=np.einsum('ij,ij->j',res,res);np.testing.assert_allclose(energy,got['raw_energy'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(remaining,got['residual_energy'],atol=1e-12,rtol=1e-10)
        for e,v,ratio in zip(energy,remaining,got['residual_energy_fraction']):
            if e<=1e-20:assert ratio is None
            else:assert abs(v/e-ratio)<1e-9
        singular=np.linalg.svd(res,compute_uv=False);np.testing.assert_allclose(singular,got['residual_singular_values'],atol=1e-11,rtol=1e-9)
        rank=0 if singular[0]<1e-12 else sum(singular>max(singular[0]*1e-10,1e-12));assert rank==got['residual_rank'] and got['nuisance_rank']==sum(s>1e-10) and got['rows']==36
    assert len(r['states'])==46 and r['summary']==dict(states=46,doses=307,bank_members=21,response_fits=0,simulation_steps=0)
    # Verify every extracted historical comparison back to its existing review;
    # their different estimands are preserved and not pooled as one leaderboard.
    old={n:read(HISTORY.parent/n/'verified_review.json') for n in OLD};h=r['historical']
    for group in ('overall','arrival'):assert h['online'][group]=={n:v['mae'] for n,v in old['online_reheat']['metrics'][group].items()}
    assert h['online']['active_fraction']==old['online_reheat']['active_occupied_reheat_fraction']
    for name,target in (('increment','reheat_increment'),('anchored','anchored_reheat')):
        assert h[name]['overall']=={n:v['mae'] for n,v in old[target]['scores']['overall'].items()}
        assert h[name]['gates_pass']==sum(old[target]['gates'].values()) and h[name]['gates_total']==len(old[target]['gates'])
    assert h['online']['gates_pass']==sum(old['online_reheat']['gates'].values()) and h['online']['gates_total']==len(old['online_reheat']['gates'])
    for k,v in h['identifiability'].items():assert v==old['reheat_identifiability'][k]
    assert h['anchored']['checks']==old['anchored_reheat']['checks']
    for k,src in (('shape','reheat_shape_development_20261204'),('size','size_response_development_20261204')):
        assert h[k]['overall']==old[src]['metrics']['overall'] and h[k]['gates']==old[src]['gates'] and h[k]['passed']==old[src]['passed']
    assert h['group_readout']['gates']==old['reheat_group_readout']['gates'] and h['group_readout']['passed']==old['reheat_group_readout']['one_case_readout_screen_pass'] and h['group_readout']['changes']==old['reheat_group_readout']['actual_changed_predictions']
    assert h['grouped']==dict(passed=old['grouped_reheat']['passed'],scores=old['grouped_reheat']['scores'],limitations=old['grouped_reheat']['limitations'])
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),doses=307,states=46,bank_contrasts=307*21,history_input_projections=46*21,max_OLS_vs_SVD_residual_difference=maxerr,historical_families=8,checks='Allimmutableparents/sources; independent scalaroldbank contrasts/thresholds/patternexistence; input-only SVD projection versus OLS with all energies/ranks; exacthistoricalmetricextraction. No learnedgains or temperaturepredictions.'))
    print('RESPONSE_DESIGN_INDEPENDENT_AUDIT_PASS',maxerr)

if __name__=='__main__':main()

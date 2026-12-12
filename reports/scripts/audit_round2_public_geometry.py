"""Independent public-map partitions, response joins and rank correlations."""
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata
from collect_round2_public_metadata import OUT,DEPLOY,ROOT,REPO,read,sha,write,check

def rank_correlation(rows,h,feature):
    if len(rows)<3:return None
    x=np.array([r[feature] for r in rows]);y=np.array([r['gain_'+str(h)] for r in rows])
    if np.ptp(x)==0 or np.ptp(y)==0:return None
    x=rankdata(x);y=rankdata(y);x-=np.mean(x);y-=np.mean(y)
    return float((x@y)/np.sqrt((x@x)*(y@y)))

def main():
    plan=check();r=read(OUT/'verified_review.json');assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['source_sha256']==sha(REPO/'reports/scripts/analyze_round2_public_geometry.py')
    snapshots={};room_checks=0
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];snap=read(OUT/(key+'.json'));snapshots[key]=snap
        assert sha(OUT/(key+'.json'))==r['snapshots'][key] and snap['simulation_steps']==0 and snap['pure_public_mapping_exact']
        assert snap['labels_sha256']==sha(OUT/(key+'.labels.npz'))
        zone=np.load(ROOT/item['folder']/'zone_map.npy',allow_pickle=False)
        with np.load(OUT/(key+'.labels.npz'),allow_pickle=False) as f:labels=f['labels']
        binary=zone==0;parts,n=ndimage.label(binary,structure=ndimage.generate_binary_structure(2,1));np.testing.assert_array_equal(labels>0,binary)
        assert len(snap['rooms'])==n;seen=set()
        for v,g in snap['rooms'].items():
            mask=labels==int(v.split('_')[1]);component=np.unique(parts[mask]);assert len(component)==1 and component[0]>0
            assert int(component[0]) not in seen;seen.add(int(component[0]));np.testing.assert_array_equal(mask,parts==component[0]);cells=int(mask.sum());assert cells==g['cells']
            boundary=int(np.sum(mask&~np.roll(mask,1,axis=0))+np.sum(mask&~np.roll(mask,-1,axis=0))+np.sum(mask&~np.roll(mask,1,axis=1))+np.sum(mask&~np.roll(mask,-1,axis=1)))
            assert boundary==g['boundary_faces'] and abs(g['area_m2']-.04*cells)<1e-10 and abs(g['volume_proxy_m3']-.12*cells)<1e-10
            norm=g['flow_normalization'];native=g['observed_normalized_flow']*np.sqrt(norm['sample_variance'])+norm['sample_mean'];assert abs(native-g['nominal_flow_m3s'])<1e-12
            assert g['room']=='room_'+v.split('_')[1] and g['room'] in snap['assignments'][g['ahu']];room_checks+=1
    base=DEPLOY.parent/'reheat_shape_development_20261204'
    with np.load(base/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{b}' for c,o,b in zip(a['case'],a['origin'],a['arm'])]);by_state={};dose_count=0
    for s in r['checkpoints']:
        m=(a['case']==s['case'])&(a['origin']==s['origin']);meta=snapshots[s['case']]['rooms'][s['vav']];assert s['area_m2']==meta['area_m2'] and s['nominal_flow']==meta['nominal_flow_m3s'] and s['room_cells']==meta['cells']
        np.testing.assert_allclose(s['flow_per_area'],a['x'][m,1][0]/s['area_m2'],atol=1e-12)
        gains={5:[],10:[],30:[]};active=0
        for key in sorted(set(ids[m])):
            ix=np.flatnonzero(ids==key);ix=ix[np.argsort(a['x'][ix,9])];x=a['x'][ix];y=a['y'][ix];drive=max(x[0,1],0)*max(x[0,4]-x[0,3],0)/50*(x[0,8]-x[0,2]);record=next(v for v in r['doses'] if v['dose']==key)
            assert abs(drive-record['drive'])<1e-12;np.testing.assert_array_equal(y,record['effect_K']);dose_count+=1
            if max(abs(y))>1e-4:
                active+=1
                for h,j in ((5,0),(10,1),(30,5)):gains[h].append(abs(float(y[j]/drive)))
        assert active==s['active_doses']
        for h in gains:
            actual=None if not gains[h] else float(np.median(gains[h]));assert actual==s['gain_'+str(h)]
        by_state[s['state']]=s
    assert dose_count==len(r['doses'])==307 and len(by_state)==46
    active=[v for v in by_state.values() if v['active_doses']];assert len(active)==14
    grouped={'all_active_checkpoints':active}
    grouped.update({source:[v for v in active if v['source']==source] for source in ('original','examined_new')})
    grouped['building_median_sensitivity']=[{k:float(np.median([v[k] for v in active if v['building']==b])) for k in ('gain_5','gain_10','gain_30','inverse_area','flow_per_area','boundary_per_area','nominal_flow')} for b in sorted(set(v['building'] for v in active))]
    for group,rows in grouped.items():
        for h in (5,10,30):
            for feature in ('inverse_area','flow_per_area','boundary_per_area','nominal_flow'):
                row=r['correlations'][group][f'{h}min:{feature}'];assert row['n']==len(rows);actual=rank_correlation(rows,h,feature)
                if actual is None:assert row['spearman'] is None
                else:assert abs(actual-row['spearman'])<1e-12
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),case_snapshots=len(snapshots),room_snapshots=room_checks,checkpoint_joins=len(by_state),doses=dose_count,checks='SciPy4-connected partitions matched to persisted simulator-runtime OpenCV component IDs without assuming label ordering; all public room-cell/area/perimeter counts and nominal-observation de-normalization; all307public response-drive joins and46checkpoint rows; all48rank-correlations includingundefinedcases andbuilding-median sensitivity; no forecast/model changes.'))
    print('PUBLIC_GEOMETRY_INDEPENDENT_AUDIT_PASS',len(snapshots),room_checks,dose_count)

if __name__=='__main__':main()

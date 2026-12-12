"""Descriptive metadata/response joins; never fits or modifies a forecast."""
import json
import numpy as np
from scipy.stats import spearmanr
from collect_round2_public_metadata import OUT,DEPLOY,REPO,check,read,sha,write

def association(rows):
    result={}
    for h in (5,10,30):
        key='gain_'+str(h)
        for feature in ('inverse_area','flow_per_area','boundary_per_area','nominal_flow'):
            x=np.array([r[feature] for r in rows]);y=np.array([r[key] for r in rows])
            result[f'{h}min:{feature}']=dict(n=len(rows),spearman=None if len(rows)<3 or np.ptp(x)==0 or np.ptp(y)==0 else float(spearmanr(x,y).statistic))
    return result

def main():
    plan=check();metadata={};states={};snapshots={}
    assert read(OUT/'status.json')['status']=='complete_verified'
    for item in plan['cases']:
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json');d=read(path);assert d['protocol_sha256']==sha(OUT/'protocol.json') and d['simulation_steps']==0
        snapshots[key]=sha(path);metadata[key]=d
        trace=read(REPO/item['trace']);old=trace['public_metadata']
        assert old['ahu_zone_assignments']==d['assignments']
        for v,r in d['rooms'].items():
            assert r['flow_field'] in old['observation_field_names']
            n=old['observation_normalization_metadata'].get(r['flow_field'],dict(sample_mean=0.,sample_variance=1.))
            assert n['sample_mean']==r['flow_normalization']['sample_mean'] and n['sample_variance']==r['flow_normalization']['sample_variance']
        for s in trace['states']:states[(key,s['index'])]=s
    base=DEPLOY.parent/'reheat_shape_development_20261204'
    with np.load(base/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);checkpoint=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);rows=[];dose_rows=[]
    for key in sorted(set(checkpoint)):
        m=checkpoint==key;case=str(a['case'][m][0]);origin=int(a['origin'][m][0]);s=states[(case,origin)];d=metadata[case];room=d['rooms'][s['vav']];x=a['x'][m];y=a['y'][m];dose=ids[m];amp=a['amplitude_conditional_template'][m];active=[];dose_stats=[]
        for k in sorted(set(dose)):
            ix=np.flatnonzero(dose==k);ix=ix[np.argsort(x[ix,9])];np.testing.assert_array_equal(x[ix,9],[5,10,15,20,25,30]);drive=max(x[ix[0],1],0)*max(x[ix[0],4]-x[ix[0],3],0)/50*(x[ix[0],8]-x[ix[0],2]);assert abs(drive)>1e-12
            label=bool(max(abs(y[ix]))>1e-4)
            if label:active.append(ix)
            record=dict(dose=k,active=label,drive=float(drive),effect_K=y[ix].tolist(),amplitude_K=amp[ix].tolist(),horizons_min=x[ix,9].tolist())
            dose_stats.append(record);dose_rows.append(record)
        rec=dict(state=key,case=case,origin=origin,building=str(a['building'][m][0]),source=d['case']['source'],window=str(a['window'][m][0]),climate=str(a['climate'][m][0]),vav=s['vav'],room=room['room'],ahu=room['ahu'],room_cells=room['cells'],area_m2=room['area_m2'],volume_proxy_m3=room['volume_proxy_m3'],boundary_faces=room['boundary_faces'],nominal_flow=room['nominal_flow_m3s'],estimated_flow=float(x[0,1]),inverse_area=1/room['area_m2'],flow_per_area=float(x[0,1])/room['area_m2'],nominal_flow_per_area=room['nominal_flow_m3s']/room['area_m2'],boundary_per_area=room['perimeter_proxy_m']/room['area_m2'],unique_doses=len(dose_stats),active_doses=len(active),conditional_amplitude_mae_K=float(np.mean(abs(amp-y))),primary_mae_K=float(np.mean(abs(a['prediction_primary'][m]-y))))
        for h,j in ((5,0),(10,1),(30,5)):
            rec['gain_'+str(h)]=None if not active else float(np.median([abs(v['effect_K'][j]/v['drive']) for v in dose_stats if v['active']]))
            rec['opposite_direction_'+str(h)]=sum(v['effect_K'][j]*v['drive']<0 for v in dose_stats if v['active'])
        rows.append(rec)
    assert len(rows)==46 and len(dose_rows)==307
    active=[r for r in rows if r['active_doses']];assert len(active)==14
    by_building=[]
    for b in sorted(set(r['building'] for r in active)):
        group=[r for r in active if r['building']==b];by_building.append(dict(building=b,**{k:float(np.median([r[k] for r in group])) for k in ('gain_5','gain_10','gain_30','inverse_area','flow_per_area','boundary_per_area','nominal_flow')}))
    correlations={'all_active_checkpoints':association(active),'building_median_sensitivity':association(by_building)}
    for source in ('original','examined_new'):correlations[source]=association([r for r in active if r['source']==source])
    flows=sorted(set(r['nominal_flow_m3s'] for d in metadata.values() for r in d['rooms'].values()))
    consistency={}
    for b in sorted(set(d['case']['building'] for d in metadata.values())):
        ds=[d for d in metadata.values() if d['case']['building']==b];first=ds[0]
        same=all(d['rooms']==first['rooms'] and d['assignments']==first['assignments'] for d in ds);assert same
        consistency[b]=dict(cases=len(ds),rooms=len(first['rooms']),total_area_m2=sum(r['area_m2'] for r in first['rooms'].values()),room_area_min_m2=min(r['area_m2'] for r in first['rooms'].values()),room_area_max_m2=max(r['area_m2'] for r in first['rooms'].values()),weather_geometry_flow_identical=same)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),snapshots=snapshots,summary=dict(cases=len(metadata),buildings=len(consistency),checkpoints=len(rows),active_checkpoints=len(active),doses=len(dose_rows),simulation_steps=0,nominal_flow_values_m3s=flows),buildings=consistency,checkpoints=rows,doses=dose_rows,correlations=correlations,scope=plan['scope'])
    write(OUT/'verified_review.json',result);print('PUBLIC_GEOMETRY_DIAGNOSIS',json.dumps(dict(summary=result['summary'],correlations=correlations)),flush=True)

if __name__=='__main__':main()

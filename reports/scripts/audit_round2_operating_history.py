"""Independent public-history projection, causal cutoffs and support matching."""
import copy
import numpy as np
from analyze_round2_operating_history import OUT,ARRIVAL,PARENT,GEOMETRY,REPO,read,write,sha
from round2_public_operating_history import project
from audit_round2_reheat_shape import raw

def summary(a,n):
    w=a[len(a)-n-1:];valve=w[:,2];flow=w[:,1]
    return [np.mean(valve),np.std(valve),valve[-1]-valve[0],sum(valve==0)/len(w),np.mean(flow),np.std(flow),w[-1,3]-w[0,3],w[-1,4]-w[0,4],w[-1,6]-w[0,6],np.mean(w[:,9]),np.mean(w[:,10]),sum(w[i,8]!=w[i-1,8] for i in range(1,len(w))),w[-1,7]-w[0,7],sum(abs(valve[i]-valve[i-1]) for i in range(1,len(w)))]

def main():
    plan=read(OUT/'protocol.json');r=read(OUT/'verified_review.json');assert r['protocol_sha256']==sha(OUT/'protocol.json')
    for n,h in plan['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in plan['inputs'].items():assert sha(REPO/n)==h
    cases=read(GEOMETRY/'protocol.json')['cases'];traces={item['building']+'__'+item['weather']:read(REPO/item['trace']) for item in cases}
    histories={};n_events=0
    for key,record in r['records'].items():
        trace=traces[record['case']];o=record['origin'];s=next(s for s in trace['states'] if s['index']==o);j=s['target'];assert trace['vavs'][j]==record['vav']
        ahus=sorted(trace['public_metadata']['ahu_zone_assignments'],key=lambda n:int(n.rsplit('_',1)[1]));room=record['vav'].replace('VAV_','room_');fan=[h for h in ahus if room in trace['public_metadata']['ahu_zone_assignments'][h]];assert len(fan)==1;fi=ahus.index(fan[0]);rows=[]
        for t in range(o+1):
            p=trace['public_prefix'][t];assert p['index']==t;v=p['raw'][j];command=p['command'];assert abs((command['continuous_action'][s['valve_index']]+1)/2-v[1])<=3e-8
            assert p['pump_on']==command['discrete_action'][-1]
            rows.append([t]+v+[p['received_temperature_K'][j],p['headcount'],p['comfort_mode'],p['pump_on'],command['discrete_action'][fi]])
        a=np.array(rows,float);np.testing.assert_array_equal(a[-37:],record['past37'])
        for steps in (6,12,36):np.testing.assert_allclose(summary(a,steps),record['summaries'][str(steps*5)],atol=2e-12,rtol=1e-12)
        histories[key]=summary(a,12);expected=[]
        for t in range(max(1,o-36),o-1):
            dv=a[t,2]-a[t-1,2]
            if abs(dv)<=.01:continue
            expected.append(t)
        assert expected==[e['index'] for e in record['natural_events']]
        for e in record['natural_events']:
            t=e['index'];assert t+2==e['last_received_index']<=o;n_events+=1
            values=dict(delta_valve=a[t,2]-a[t-1,2],received_increment_before_K=a[t+1,6]-a[t,6],received_increment_after_K=a[t+2,6]-a[t+1,6],second_difference_K=a[t+2,6]-2*a[t+1,6]+a[t,6],supply_proxy_drift_K=a[t+1,3]-a[t-1,3],water_sensor_drift_K=a[t+1,4]-a[t-1,4],flow_proxy_drift=a[t+1,1]-a[t-1,1])
            for n,v in values.items():assert abs(e[n]-v)<1e-12
            assert e['direction']==('increase' if values['delta_valve']>0 else 'decrease')
            assert e['stable_mode_people']==(len(set(a[t-1:t+2,7]))==len(set(a[t-1:t+2,8]))==1)
            assert e['stable_pump_fan']==(len(set(a[t-1:t+2,9]))==len(set(a[t-1:t+2,10]))==1)
        # Poison private branches and every unreceived suffix, including the
        # next-returned sensor stored at the current decision. Projection unchanged.
        poisoned=dict(trace);poisoned['states']=None;poisoned['private_telemetry']=None;poisoned['branches']=None
        poisoned['public_prefix']=[{k:v for k,v in p.items() if k!='next_received_temperature_K'} for p in trace['public_prefix'][:o+1]]+[None]*(len(trace['public_prefix'])-o-1)
        for p in poisoned['public_prefix'][:o+1]:p['next_received_temperature_K']=None
        np.testing.assert_array_equal(project(poisoned,s),a)
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])]);unique=sorted(set(ids));first=np.array([np.flatnonzero(ids==k)[0] for k in unique]);x=a['x'][first];area=a['area'][first];bs=a['building'][first];ss=states[first]
    base=np.column_stack([raw(x),np.log(area/100),np.log1p(100*x[:,1]/area)]);h=np.array([histories[s] for s in ss]);descriptors={'current_size':base,'with_history':np.column_stack([base,h])};oldmodels=read(PARENT/'fold_models.json')
    assert set(r['neighbors'])==set(unique) and len(r['records'])==46
    for b,fold in r['folds'].items():
        train=bs!=b;test=~train;assert not np.any(bs[train]==b)
        for name,full in descriptors.items():
            m=fold[name];mean=full[train].mean(0);scale=np.maximum(full[train].std(0),1e-8);np.testing.assert_allclose(mean,m['mean'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(scale,m['scale'],atol=1e-12,rtol=1e-12)
            assert m['training_doses']==np.array(unique)[train].tolist()
            if name=='current_size':
                prior=oldmodels[b]['model']['gate']['size'];np.testing.assert_allclose(mean,prior['mean'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(scale,prior['scale'],atol=1e-12,rtol=1e-12)
            z=(full-mean)/scale
            for i in np.flatnonzero(test):
                choices=[]
                for state in sorted(set(ss[train])):
                    ix=np.flatnonzero(train&(ss==state));dist=np.sum((z[ix]-z[i])**2,axis=1)/z.shape[1];j=int(ix[np.argmin(dist)]);choices.append((float(min(dist)),str(state),j))
                selected=sorted(choices,key=lambda p:(p[0],p[1]))[:3];actual=r['neighbors'][unique[i]][name]
                assert [unique[j] for _,_,j in selected]==[v['dose'] for v in actual]
                for (d,s,j),v in zip(selected,actual):
                    assert v['state']==s and v['building']==bs[j]!=b and v['active']==(max(abs(a['y'][ids==unique[j]]))>1e-4)
                    assert abs(v['rms_distance']-np.sqrt(d))<1e-11
    assert r['summary']==dict(states=46,doses=307,cases=27,buildings=9,natural_events=n_events,simulation_steps=0)
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),states=46,doses=307,causal_suffix_poison_checks=46,neighbor_lists=614,natural_events=n_events,checks='Public whitelist/target/fan-command mapping, direct window statistics and event increments, all46future/private-suffix poisoning checks, wholequerybuildingexclusion/scalers, parent size-metric parity, all614nearestdistinctstate lists and postmatching labels; parents unchanged.'))
    print('OPERATING_HISTORY_INDEPENDENT_AUDIT_PASS',n_events)

if __name__=='__main__':main()

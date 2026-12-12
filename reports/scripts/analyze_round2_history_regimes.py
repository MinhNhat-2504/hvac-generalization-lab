"""Post-hoc error partitions for the fixed history/mode screen; no new fit."""
import json
from pathlib import Path
import numpy as np
from run_round2_room_dynamics import REPO,CASES,sha,write
from round2_forecast_regimes import RegimeLabels,FAN_NAMES,MODE_NAMES

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'history_regime_diagnostic'


def partition(values,labels,names,mask):
    values=np.asarray(values);labels=np.asarray(labels);mask=np.asarray(mask,dtype=bool)
    if values.shape!=labels.shape or values.shape!=mask.shape:raise ValueError('Partition dimensions differ')
    if np.any((labels[mask]<0)|(labels[mask]>=len(names))):raise ValueError('Uncovered partition labels')
    rows=[]
    for i,name in enumerate(names):
        selected=mask&(labels==i);v=values[selected]
        rows.append(dict(name=name,count=int(v.size),sum=float(v.sum()),mean=float(v.mean()) if v.size else None))
    if sum(r['count'] for r in rows)!=int(mask.sum()) or not np.isclose(sum(r['sum'] for r in rows),values[mask].sum(),rtol=0,atol=1e-9):raise ValueError('Disjoint partition does not close')
    return rows


def metrics(error):
    e=np.asarray(error)
    return dict(count=int(e.size),mae_K=float(abs(e).mean()),bias_K=float(e.mean()),p90_absolute_K=float(np.quantile(abs(e),.9))) if e.size else None


def row(name,mask,old,new,history,event,required):
    return dict(name=name,old=metrics(old[mask]),new=metrics(new[mask]),
        excess_absolute_sum_K=float((abs(new[mask])-abs(old[mask])).sum()),
        history_shift=metrics(history[mask]),event_shift=metrics(event[mask]),required_background=metrics(required[mask]))


def main():
    OUT.mkdir(parents=True,exist_ok=True);review=json.loads((BASE/'history_background/verified_review.json').read_text());inputs={};cases=[]
    if review['status']!='complete_verified' or review['forecast_qualified']:raise ValueError('Unexpected parent screen')
    for case in CASES:
        key='__'.join(case);folder=BASE/'history_background';regfolder=BASE/'forecast_regimes'
        paths=dict(history=folder/(key+'.npz'),history_json=folder/(key+'.json'),regimes=regfolder/(key+'.npz'),regimes_json=regfolder/(key+'.json'),
                   original=BASE/'room_dynamics'/(key+'.npz'),shared=BASE/'schedule_forcing'/(key+'.npz'),curve=BASE/'horizon_residual'/(key+'.npz'))
        if sha(paths['history'])!=review['inputs'][key]['arrays'] or sha(paths['history_json'])!=review['inputs'][key]['json']:raise ValueError('History parent changed')
        reg=json.loads(paths['regimes_json'].read_text())
        if reg['status']!='complete_exact_replay' or sha(paths['regimes'])!=reg['arrays_sha256'] or sha(paths['original'])!=reg['original_arrays_sha256']:raise ValueError('Regime evidence differs')
        arrays={}
        for name in ('history','regimes','original','shared','curve'):
            with np.load(paths[name],allow_pickle=False) as a:arrays[name]={n:a[n] for n in a.files}
        a=arrays['history'];r=arrays['regimes'];s=arrays['shared'];original=arrays['original'];tags=arrays['curve']['tags']
        x=r['features'][:881];ix=a['index'];n=x.shape[1];shape=(881,n)
        if not np.array_equal(r['index'][:881],ix) or not np.array_equal(original['targets'][:881],s['targets']):raise ValueError('Labels aligned to a different trace')
        if not np.array_equal(a['features'][:,:,1:],x[:,:,1:4]):raise ValueError('Public history features differ')
        rebuilt=[];labeler=RegimeLabels()
        for frame in x:rebuilt.append(labeler.update(frame))
        for j,name in enumerate(('fan_state','mode','age','supply_gap')):
            if not np.array_equal(np.array([v[j] for v in rebuilt]),r[name][:881]):raise ValueError('Regime reconstruction differs')
        p=a['predictions'];target=s['targets'];old=p[:,1]-target;new=p[:,3]-target
        history=p[:,2]-p[:,0];event=(p[:,3]-p[:,2])-(p[:,1]-p[:,0]);required=target-p[:,0]
        if not np.allclose(new-old,history+event,atol=3e-12,rtol=0):raise ValueError('Forecast shift identity differs')
        stable=np.broadcast_to((tags[:,0]<0)[:,None],shape);occupied=np.broadcast_to(s['occupied'][:,None],shape);burn=np.broadcast_to((ix>=288)[:,None],shape)
        if not np.array_equal(event[stable],np.zeros(int(stable.sum()))):raise ValueError('Unexpected event shift in stable period')
        # Training h1 residuals must equal the independently saved next target
        # minus aligned baseline at the original prediction, before it was seen.
        for j in np.flatnonzero(a['label_h']==1):
            origin=int(a['label_origin'][j]);label_index=int(a['label_index'][j])
            if label_index!=origin+1 or not np.allclose(a['label_y'][j],required[origin-1],atol=3e-12,rtol=0):raise ValueError('Background label does not match public target')
        selected=burn&occupied
        family={}
        for name,labels,names in (('fan',r['fan_state'][:881],FAN_NAMES),('hvac',r['mode'][:881],MODE_NAMES),
             ('event',np.broadcast_to((tags[:,0]>=0)[:,None].astype(int),shape),('stable','event'))):
            family[name]=[row(label,selected&(labels==j),old,new,history,event,required) for j,label in enumerate(names)]
            partition(abs(new)-abs(old),labels,names,selected)
        joint=[]
        for fi,fn in enumerate(FAN_NAMES):
            for mi,mn in enumerate(MODE_NAMES):joint.append(row(fn+'/'+mn,selected&(r['fan_state'][:881]==fi)&(r['mode'][:881]==mi),old,new,history,event,required))
        stable_groups=[]
        for occ,label in ((False,'unoccupied'),(True,'occupied')):
            for mi,mn in enumerate(MODE_NAMES):
                stable_groups.append(row(label+'/'+mn,burn&stable&(occupied==occ)&(r['mode'][:881]==mi),old,new,history,event,required))
        region_excess=(np.where(selected,abs(new)-abs(old),0)).sum(axis=0)
        cases.append(dict(case=key,all= row('all_prefix',burn,old,new,history,event,required),occupied=row('occupied',selected,old,new,history,event,required),
            families=family,joint=joint,stable_by_occupancy=stable_groups,
            regional_excess_sum_K=region_excess.tolist(),regressed_regions=int((region_excess>0).sum())))
        inputs[key]={name:dict(path=str(path.relative_to(REPO)),sha256=sha(path)) for name,path in paths.items()}
    result=dict(status='complete_verified',source_sha256=sha(__file__),regime_label_source_sha256=sha(REPO/'reports/scripts/round2_forecast_regimes.py'),
        parent_review_sha256=sha(BASE/'history_background/verified_review.json'),inputs=inputs,cases=cases,
        scope='Post-hoc disjoint scalar-error partitions on same four exposed prefixes. Reused public fan/cooling/reheat proxy labels, not physical mode measurements or causal attribution. No new fits/rollouts/gates, group-selected policy, independent validation or notebook.')
    write(OUT/'verified_review.json',result)
    print(json.dumps([dict(case=c['case'],occupied=c['occupied'],families=c['families']) for c in cases],indent=2))


if __name__=='__main__':main()

"""Causal-neighbor label audit within sensing regions; no model selection."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,CASES,sha,write

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'history_neighbor_diagnostic'
RADII=(.01,.05,.1)


def lag_bin(lag):
    return np.digitize(lag,[6,72,288],right=True)


def neighbors(query,origins,label_indices,features,modes,counts,comfort):
    """Features and labels arrays belong to ONE region; targets are not inputs."""
    origin=origins[query];available=(label_indices<=origin)&(origins>=288)
    available &= (counts==counts[query])&(comfort==comfort[query])
    same=np.flatnonzero(available&(modes==modes[query]));cross=np.flatnonzero(available&(modes!=modes[query]))
    if not len(same) or not len(cross):return None
    ds=np.linalg.norm(features[same]-features[query],axis=1);dc=np.linalg.norm(features[cross]-features[query],axis=1)
    ci=int(np.argmin(dc));s=int(same[np.argmin(ds)]);c=int(cross[ci]);distance=float(dc[ci])
    lag=origin-origins[c];balanced=(lag_bin(origin-origins[same])==lag_bin(lag))&(ds>=.5*distance)&(ds<=2*distance+1e-15)
    eligible=np.flatnonzero(balanced)
    matched=int(same[eligible[np.argmin(abs(ds[eligible]-distance))]]) if len(eligible) else None
    return dict(same=s,cross=c,balanced_same=matched,cross_distance=distance,
        same_distance=float(np.linalg.norm(features[s]-features[query])),
        balanced_distance=float(np.linalg.norm(features[matched]-features[query])) if matched is not None else None)


def stats(values):
    x=np.asarray(values,dtype=float)
    if not x.size:return None
    if not np.isfinite(x).all():raise ValueError('Nonfinite pair statistic')
    return dict(mean=float(x.mean()),mean_absolute=float(abs(x).mean()),median=float(np.median(x)),p90_absolute=float(np.quantile(abs(x),.9)),maximum_absolute=float(abs(x).max()))


def summarize(rows,balanced=False):
    rows=[r for r in rows if not balanced or r['balanced_same_origin'] is not None]
    if not rows:return dict(pairs=0,regions=0)
    suffix='balanced_same' if balanced else 'same'
    return dict(pairs=len(rows),regions=len({r['region'] for r in rows}),
        cooling_queries=sum(r['query_mode']==1 for r in rows),reheat_queries=sum(r['query_mode']==2 for r in rows),
        cross_label_gap=stats([r['cross_label_gap_K'] for r in rows]),
        same_label_gap=stats([r[suffix+'_label_gap_K'] for r in rows]),
        paired_absolute_gap_difference=stats([abs(r['cross_label_gap_K'])-abs(r[suffix+'_label_gap_K']) for r in rows]),
        heat_minus_cool=stats([r['heat_minus_cool_K'] for r in rows]),
        cross_distance=stats([r['cross_distance'] for r in rows]),same_distance=stats([r[suffix+'_distance'] for r in rows]),
        cross_lag_steps=stats([r['query_origin']-r['cross_origin'] for r in rows]),
        same_lag_steps=stats([r['query_origin']-r[suffix+'_origin'] for r in rows]),
        cross_other_input_gap={name:stats([r['cross_other_input_gap'][name] for r in rows]) for name in ('outside_gap','air_input','reheat_input','flow')})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=BASE/'history_regime_diagnostic/verified_review.json';audit=json.loads(parent.read_text())
    if audit['status']!='complete_verified':raise ValueError('Unverified parent')
    protocol=dict(source_sha256=sha(__file__),test_sha256=sha(REPO/'reports/scripts/test_analyze_round2_history_neighbors.py'),
        parent_sha256=sha(parent),radii=RADII,
        method='Allfourcases,stablebackgroundh1labels only,origin>=288,label available byqueryorigin,fanonsteady,occupied,HVACproxy exclusivelycooling/reheat. Match withinSAMEregion,exactpublicheadcountfeature andcomfortmode. Euclideandistance in inheritedtrend/fastgap/slowgap scales, no fittednormalization. Deterministicnearestsame/opposite; allfixedradii .01/.05/.1 reported. Sensitivitysame-mode comparator closest in distance toopposite withdistancebetween.5xand2x andsamelagbin <=6,7-72,73-288,>288steps. No outcomes inmatching. Missing supportretained.',
        scope='Posthoc exposed-labelassociation,not independentvalidation/causaleffect/proofneededfeature. Labelbaseline gains/context varybyorigin;OAT/water/history unbalancedcanconfound. No fittingnewmodel/controller/gate/threshold selection.')
    file=OUT/'protocol.json';locked=json.loads(json.dumps(protocol))
    if file.exists() and json.loads(file.read_text())!=locked:raise ValueError('Neighbor diagnostic protocol differs')
    if not file.exists():write(file,locked)
    cases=[];inputs={}
    for case in CASES:
        key='__'.join(case);entries=audit['inputs'][key]
        for entry in entries.values():
            if sha(REPO/entry['path'])!=entry['sha256']:raise ValueError('Neighbor input changed')
        inputs[key]=entries;arrays={}
        for name in ('history','regimes','shared','curve'):
            with np.load(REPO/entries[name]['path'],allow_pickle=False) as z:arrays[name]={n:z[n] for n in z.files}
        a,r,s,curve=[arrays[name] for name in ('history','regimes','shared','curve')]
        labels=np.flatnonzero(a['label_h']==1);origins=a['label_origin'][labels];label_indices=a['label_index'][labels]
        if not np.array_equal(label_indices,origins+1):raise ValueError('h1 label chronology differs')
        records=[];eligible_queries=0;eligible_regions=set()
        for region in range(a['features'].shape[1]):
            positions=origins-1;mode=r['mode'][positions,region];fan=r['fan_state'][positions,region]
            valid=(origins>=288)&s['occupied'][positions]&(fan==2)&np.isin(mode,[1,2])
            if np.any(curve['tags'][positions[valid],0]>=0):raise ValueError('Stable label contains event origin')
            indices=np.flatnonzero(valid)
            if not len(indices):continue
            o=origins[indices];li=label_indices[indices];m=mode[indices];x=a['label_x'][labels[indices],region,1:]
            y=a['label_y'][labels[indices],region];public=r['features'][o-1,region]
            n=public[:,10];comfort=s['age_mode'][o-1]
            for query in range(len(o)):
                eligible_queries+=1;eligible_regions.add(region)
                match=neighbors(query,o,li,x,m,n,comfort)
                if match is None:continue
                same,cross,balance=match['same'],match['cross'],match['balanced_same']
                if li[cross]>o[query] or li[same]>o[query] or m[cross]==m[query] or m[same]!=m[query]:raise ValueError('Invalid past-neighbor match')
                gap=float(y[query]-y[cross]);other=public[query]-public[cross]
                records.append(dict(region=region,query_origin=int(o[query]),query_mode=int(m[query]),
                    cross_origin=int(o[cross]),cross_label_index=int(li[cross]),same_origin=int(o[same]),same_label_index=int(li[same]),
                    balanced_same_origin=int(o[balance]) if balance is not None else None,
                    query_label_K=float(y[query]),cross_label_gap_K=gap,same_label_gap_K=float(y[query]-y[same]),
                    balanced_same_label_gap_K=float(y[query]-y[balance]) if balance is not None else None,
                    heat_minus_cool_K=gap if m[query]==2 else -gap,
                    cross_distance=match['cross_distance'],same_distance=match['same_distance'],balanced_same_distance=match['balanced_distance'],
                    cross_other_input_gap={name:float(other[j]) for name,j in (('outside_gap',4),('air_input',5),('reheat_input',6),('flow',7))}))
        rows=[dict(radius=radius,nearest=summarize([r for r in records if r['cross_distance']<=radius]),
            distance_lag_matched=summarize([r for r in records if r['cross_distance']<=radius],True)) for radius in RADII]
        cases.append(dict(case=key,eligible_queries=eligible_queries,eligible_regions=len(eligible_regions),
            queries_with_both_past_regimes=len(records),all_pairs=records,radius_summary=rows))
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(file),parent_sha256=sha(parent),inputs=inputs,cases=cases,
        scope=protocol['scope'])
    write(OUT/'verified_review.json',result)
    print(json.dumps([dict(case=c['case'],eligible_queries=c['eligible_queries'],eligible_regions=c['eligible_regions'],
        queries_with_both_past_regimes=c['queries_with_both_past_regimes'],radius_summary=c['radius_summary']) for c in cases],indent=2))


if __name__=='__main__':main()

"""Past-only groups, frozen future input contrasts; no thermal outcome use."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write
from round2_reheat_groups import fit_groups,test_groups
from round2_online_reheat import SHAPES

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'reheat_past_groups'
CUTS=tuple(range(288,1152,144))


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(n=int(a.size),mean=float(a.mean()) if a.size else None,median=float(np.median(a)) if a.size else None,
        p90=float(np.quantile(a,.9)) if a.size else None,maximum=float(a.max()) if a.size else None)


def pair_stats(rows):
    return dict(relative_rmse=stats([r['future_relative_rmse'] for r in rows]),
        above_1percent=sum(r['exceeds_1percent'] for r in rows),above_10percent=sum(r['exceeds_10percent'] for r in rows))


def main():
    OUT.mkdir(parents=True,exist_ok=True);trace=BASE/'reheat_input_trace'
    parent=trace/'verified_review.json';review=json.loads(parent.read_text())
    if review['status']!='complete_verified' or sha(trace/'public_trace.npz')!=review['arrays_sha256']:raise ValueError('Unverified trace')
    protocol=dict(sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_reheat_groups.py','test_round2_reheat_groups.py','analyze_round2_reheat_groups.py')},
        parent_review_sha256=sha(parent),input_sha256=sha(trace/'public_trace.npz'),cuts=CUTS,shape_order=SHAPES,
        design='Exactly Denver7 saved public-input trace;no simulation/thermallearner. Same eligible occupied/fanon/reheatpositive inputdiffrows afterburn288. Fit atfixed12hour144step cuts288..1008;strictorigin<cut,labelavailability<=cut. Minimum48pastrows. Conditionaldoseprojection on3nonheatdiffs+12historylevel/diffs,center/scaleusingPASTonly. Nonconstantthreshold1e-12,heatvariation>1e-10,residualnorm>1e-8*totalnorm;OLS rcond1e-10. Positive residualcosine>1-1e-8;ascendingcomplete-linkgrouping,notunionfind. Unsupportedshapesexplicitlyexcluded,notcollapsed.',
        evaluation='Freezegroupmembership,positivepairscale,nuisancecoefficientsandnormalizationatcut;checkONLYinputcontrasts over[cut,cut+144),labelavailability<=end. Allwithin andcrossgrouppairs retained;future aggregationrequires>=12eligible rows perregion/window. Contrasts normalizedbyPAST targetshape residualRMS;1%/10% descriptive cutoffs,not sensornoise/CI/controllergates. Neverrefit onfuture. Preservefuturemissing support. DoNOTloadtemperaturelabels,predictionerrors,gain,lossorweights for grouping/evaluation.',
        scope='Input-shape discrimination on already-exposed singlecase,not identifiedphysicalthresholds/causalreheat/temperatureaccuracy/control/score/independentvalidation. No gate/grid/weight edit.')
    lock=OUT/'protocol.json';expected=json.loads(json.dumps(protocol))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Past-group protocol differs')
    if not lock.exists():write(lock,expected)
    # Eagerly load only allowed public input/history/availability arrays once.
    with np.load(trace/'public_trace.npz',allow_pickle=False) as a:
        ix=a['index'];label=a['label_index'];dose=a['dose'];bg=a['background'];s=a['stratum'];eligible=a['eligible']
    records=[];by_cut=[];within_all=[];between_all=[]
    for cut in CUTS:
        usable=[];future_supported=[];within=[];between=[]
        for z in range(dose.shape[1]):
            mask=eligible[1:,z]&(ix[1:]>=288)&(s[1:,z,1]>0)&(s[1:,z,2]>0)
            mask&=(dose[1:,z,0,3]>1e-10)|(dose[:-1,z,0,3]>1e-10)
            origins=ix[1:][mask];available=label[1:][mask]
            h=np.diff(dose[:,z,1:,3],axis=0)[mask]
            nonheat=np.diff(dose[:,z,0,:3],axis=0)[mask]
            b=bg[:,z,[1,2,3,4,5,7]]
            x=np.column_stack([nonheat,np.diff(b,axis=0)[mask],b[1:][mask]])
            fit=fit_groups(h,x,origins,available,cut);test=test_groups(fit,h,x,origins,available,cut+144)
            if fit['status']=='past_input_groups' and fit['supported_shapes']:
                usable.append(fit)
                if test['future_rows']>=12:
                    future_supported.append(test);within.extend(test['pairs']);between.extend(test['between_pairs'])
            records.append(dict(cut=cut,region=z,fit=fit,future=test))
        row=dict(cut=cut,end=cut+144,fit_supported_regions=len(usable),future_supported_regions=len(future_supported),
            supported_shapes=stats([r['supported_shapes'] for r in usable]),groups=stats([len(r['groups']) for r in usable]),
            future_rows=stats([r['future_rows'] for r in future_supported]),within_groups=pair_stats(within),between_groups=pair_stats(between))
        by_cut.append(row);within_all.extend(within);between_all.extend(between)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(lock),parent_review_sha256=sha(parent),
        input_sha256=sha(trace/'public_trace.npz'),cuts=by_cut,records=records,
        within_group_future=pair_stats(within_all),between_group_future=pair_stats(between_all),
        scope=protocol['scope'],interpretation='Grouping/support is input-only and causal in time. Near-proportional past shapes can diverge under new excitation;stable pairs remain observationalaliases in these windows. Crossgroupinputcontrast is not proof of different predictedtemperature or identifiedphysicalthreshold. Pair-windows overlap withinonecase;notindependenttrials.')
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(cuts=by_cut,within=result['within_group_future'],between=result['between_group_future']),indent=2))


if __name__=='__main__':main()

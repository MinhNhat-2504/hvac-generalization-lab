"""Posthoc dose-only control for frozen history-conditioned input groups."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write
from round2_reheat_groups import fit_groups,test_groups
from analyze_round2_reheat_groups import CUTS,stats,pair_stats

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'reheat_past_groups/dose_only_control_v2'


def main():
    OUT.mkdir(parents=True,exist_ok=True);primary=BASE/'reheat_past_groups/verified_review.json';trace=BASE/'reheat_input_trace/public_trace.npz'
    parent=json.loads(primary.read_text())
    if parent['status']!='complete_verified' or sha(trace)!=parent['input_sha256']:raise ValueError('Primary/input differs')
    plan=dict(source_sha256=sha(__file__),helper_sha256=sha(REPO/'reports/scripts/round2_reheat_groups.py'),
        primary_sha256=sha(primary),input_sha256=sha(trace),cuts=CUTS,
        method='Posthoc diagnosticcontrol only,notreplacementofprimarygroups. Samepublicinput/eligibility/cuts/support/normalization/complete-link/positive-scale/futureguard asprimary. Setnuisancematrixtooneconstantzero placeholder (interceptonly);avoidsfrozenhelperempty-listbool-indexedgecase,rather thanretuningthresholds. No thermaloutcome/readout/control/weightchange;allmissingfuturecellskept. Compare input-only scale/affine aliases withhistory-conditioned ones.')
    lock=OUT/'protocol.json';proposal=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=proposal:raise ValueError('Control plan differs')
    if not lock.exists():write(lock,proposal)
    with np.load(trace,allow_pickle=False) as a:ix=a['index'];label=a['label_index'];dose=a['dose'];s=a['stratum'];eligible=a['eligible']
    records=[];summaries=[];all_within=[];all_between=[]
    for cut in CUTS:
        fits=[];future=[];within=[];between=[]
        for z in range(dose.shape[1]):
            mask=eligible[1:,z]&(ix[1:]>=288)&(s[1:,z,1]>0)&(s[1:,z,2]>0)
            mask&=(dose[1:,z,0,3]>1e-10)|(dose[:-1,z,0,3]>1e-10)
            origins=ix[1:][mask];labels=label[1:][mask];h=np.diff(dose[:,z,1:,3],axis=0)[mask];x=np.zeros((len(h),1))
            fit=fit_groups(h,x,origins,labels,cut);test=test_groups(fit,h,x,origins,labels,cut+144)
            if fit['status']=='past_input_groups' and fit['supported_shapes']:
                fits.append(fit)
                if test['future_rows']>=12:future.append(test);within.extend(test['pairs']);between.extend(test['between_pairs'])
            records.append(dict(cut=cut,region=z,fit=fit,future=test))
        summaries.append(dict(cut=cut,fit_supported_regions=len(fits),future_supported_regions=len(future),
            groups=stats([len(r['groups']) for r in fits]),within_groups=pair_stats(within),between_groups=pair_stats(between)))
        all_within.extend(within);all_between.extend(between)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(lock),primary_sha256=sha(primary),
        input_sha256=sha(trace),cuts=summaries,records=records,within_group_future=pair_stats(all_within),between_group_future=pair_stats(all_between),
        scope=plan['method'])
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(cuts=summaries,within=result['within_group_future']),indent=2))


if __name__=='__main__':main()

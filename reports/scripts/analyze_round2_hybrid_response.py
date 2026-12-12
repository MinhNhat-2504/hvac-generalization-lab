"""Supplementary active-branch response scoring; never changes qualification."""
import json
from pathlib import Path
from run_round2_hybrid_forecast import OUT,CASES,sha,write


def mean(a):return sum(a)/len(a)


def main():
    folder=OUT/'active_branches';reference=json.loads((folder/'verified_review.json').read_text());cases=[];pooled={};background={}
    for case in CASES:
        key='__'.join(case);path=folder/(key+'.json')
        if sha(path)!=reference['case_sha256'][key]:raise ValueError('Active evidence changed')
        d=json.loads(path.read_text());base=d['trials'][0];actual0=base['actual'][-1]
        row=dict(building=case[0],weather=case[1],background_mae_K={},responses={})
        for name in ('dynamic','damped','hybrid'):
            e=[abs(p-t) for p,t in zip(base['forecasts'][name][-1],actual0)]
            row['background_mae_K'][name]=mean(e);background.setdefault(name,[]).extend(e)
        for trial in d['trials'][1:]:
            actual=[a-b for a,b in zip(trial['actual'][-1],actual0)];predicted=[a-b for a,b in zip(trial['forecasts']['dynamic'][-1],base['forecasts']['dynamic'][-1])]
            error=[abs(p-t) for p,t in zip(predicted,actual)];zero=[abs(t) for t in actual]
            mask=[i for i,t in enumerate(actual) if abs(t)>=.01]
            row['responses'][trial['name']]=dict(mae_K=mean(error),zero_response_mae_K=mean(zero),
                mean_actual_effect_K=mean(actual),mean_predicted_effect_K=mean(predicted),
                informative_regions=len(mask),sign_agreement=None if not mask else mean([float(predicted[i]*actual[i]>0) for i in mask]))
            pooled.setdefault('model_error',[]).extend(error);pooled.setdefault('zero_error',[]).extend(zero)
        cases.append(row)
    result=dict(status='complete_verified',source_sha256=sha(__file__),active_review_sha256=sha(folder/'verified_review.json'),
        background_mae_K={k:mean(v) for k,v in background.items()},response_mae_K=mean(pooled['model_error']),zero_response_mae_K=mean(pooled['zero_error']),cases=cases,
        scope='Supplementary descriptive endpoint response diagnostic on same four exposed active states; no new gate, tuning, control or independent confirmation. Sign agreement scored where absolute actualeffect>=.01K. Learned response is identical for hybrid and ARX by construction.')
    write(folder/'response_review.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()

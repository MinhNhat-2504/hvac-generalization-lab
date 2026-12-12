"""Supplementary descriptive horizon profile; no new gate or model fitting."""
import json
import numpy as np
from run_round2_anchored_forcing import OUT,DIRECT,CASES,sha,write
from run_round2_direct_forcing import OLD
from run_round2_hybrid_forecast import OLD as POINTS,OUT as HYBRID

NAMES=('persistence','linear','legacy','dynamic','damped','hybrid','direct','anchor')


def summarize(x):return dict(mae_K=sum(abs(v) for v in x)/len(x),bias_K=sum(x)/len(x),count=len(x))


def main():
    rows=[];hashes={};age_errors={name:[] for name in NAMES}
    raw=[]
    for case in CASES:
        key='__'.join(case);paths=(OLD/(key+'.json'),DIRECT/(key+'.json'),OUT/(key+'.json'))
        old,direct,anchor=[json.loads(p.read_text()) for p in paths]
        raw.append((old,direct,anchor));hashes[key]=[sha(p) for p in paths]
        with np.load(POINTS/(key+'.npz')) as p,np.load(HYBRID/(key+'.npz')) as h,np.load(DIRECT/(key+'.npz')) as d,np.load(OUT/(key+'.npz')) as a:
            i=int(np.flatnonzero(p['index']==865)[0]);target=p['targets'][i]
            values={name:p['predictions'][i,j] for j,name in enumerate(NAMES[:4])}
            values.update(damped=values['linear'],hybrid=h['hybrid'][i],direct=d['predictions'][-1],anchor=a['predictions'][-1])
            for name,v in values.items():age_errors[name].extend((v-target).tolist())
        hashes[key]+= [sha(folder/(key+'.npz')) for folder in (POINTS,HYBRID,DIRECT,OUT)]
    age={name:summarize(e) for name,e in age_errors.items()}
    rows.append(dict(minutes=0,background=age,endpoint=age,response=None,meaning='Current physical temperature hidden by sensor age, before candidate acts; scored against saved next-sensor/pre-step target.'))
    for h in range(6):
        row=dict(minutes=5*(h+1),background={},endpoint={},response={})
        for name in NAMES:
            background=[];endpoint=[];effect=[]
            for old,direct,anchor in raw:
                def prediction(j):
                    if name=='direct':return direct['paths'][j][h]
                    if name=='anchor':return anchor['paths'][j][h]
                    return old['trials'][j]['forecasts'][name][h]
                reference=prediction(0);truth0=old['trials'][0]['actual'][h]
                for j,trial in enumerate(old['trials']):
                    pred=prediction(j);truth=trial['actual'][h];errors=[p-t for p,t in zip(pred,truth)]
                    endpoint.extend(errors)
                    if j==0:background.extend(errors)
                    else:effect.extend((p-b)-(t-a) for p,b,t,a in zip(pred,reference,truth,truth0))
            for group,x in (('background',background),('endpoint',endpoint),('response',effect)):row[group][name]=summarize(x)
        rows.append(row)
    result=dict(status='complete_verified',source_sha256=sha(__file__),inputs=hashes,rows=rows,
        scope='Supplementary post-hoc same-state error growth, not a new gate, model fit or independent experiment. Physical0minute row audits age compensation before candidate acts;5..30minute rows include it.')
    write(OUT/'horizon_profile.json',result)
    print(json.dumps([dict(minutes=r['minutes'],anchor_bg=r['background']['anchor'],arx_bg=r['background']['dynamic'],anchor_endpoint=r['endpoint']['anchor']) for r in rows],indent=2))


if __name__=='__main__':main()

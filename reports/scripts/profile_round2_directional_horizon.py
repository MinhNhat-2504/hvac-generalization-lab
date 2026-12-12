"""Post-hoc signed horizon profile; no new fitting, gate or rollout."""
import json
import numpy as np
from run_round2_directional_heads import OUT,OLD,CASES,sha,write
from run_round2_schedule_forcing import ACTIVE


def score(values):
    x=np.concatenate(values);return dict(mae_K=float(abs(x).mean()),bias_K=float(x.mean()),count=int(x.size))


def main():
    errors={h:{n:[] for n in ('shared_coupled','directional_separated')} for h in range(7)};inputs={}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text());active=json.loads((ACTIVE/(key+'.json')).read_text())
        inputs[key]=dict(json=sha(p),arrays=sha(p.with_suffix('.npz')),old_arrays=sha(OLD/(key+'.npz')),active=sha(ACTIVE/(key+'.json')))
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a,np.load(OLD/(key+'.npz'),allow_pickle=False) as old:
            k=int(np.flatnonzero(a['index']==865)[0]);target=old['targets'][k]
            for j,name in ((0,'shared_coupled'),(3,'directional_separated')):errors[0][name].append(a['predictions'][k,j]-target)
        # Reference-command path only: keep the background interpretation separate.
        target=np.asarray(active['trials'][0]['actual']);paths=np.asarray(d['paths'][0])
        for h in range(1,7):
            for j,name in ((0,'shared_coupled'),(3,'directional_separated')):errors[h][name].append(paths[j,h-1]-target[h-1])
    rows=[dict(minutes=h*5,metrics={n:score(v) for n,v in values.items()}) for h,values in errors.items()]
    write(OUT/'horizon_profile.json',dict(status='complete_verified',source_sha256=sha(__file__),inputs=inputs,rows=rows,
        scope='Posthoc descriptive profile of reused constant-reference paths; no new efficacy gate, fitting, source attribution or qualification.'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()

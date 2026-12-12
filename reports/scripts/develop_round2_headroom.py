"""One fixed empirical envelope, public labels only; whole-building exclusion."""
from pathlib import Path
import json,hashlib,time
import numpy as np
from round2_public_headroom import calibrate,envelope,metrics
from run_round2_structural_transfer import REPO,verify
OUT=REPO/'experiments/round2/analysis/public_headroom_20261205'
FILES=['experiments/round2/analysis/size_response_development_20261204/predictions.npz','experiments/round2/analysis/structural_transfer_20261204/public_labels.npz']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def main():
    verify();OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'model_lock.json').exists(),'Never overwrite locked model'
    paths=[REPO/n for n in FILES];sources=('round2_public_headroom.py','test_round2_public_headroom.py','develop_round2_headroom.py')
    plan=dict(status='fixed_development_before_envelope_fit',inputs={n:sha(REPO/n) for n in FILES},sources={n:sha(REPO/'reports/scripts'/n) for n in sources},
              method='Single symmetric logscale envelope centered .1, clipped to ORIGINALalpha support[.003,3], cap308.15. Perdose minimum radius admitting observed PUBLIC binarylabel; buildingmax then max acrossbuildings. No privatefields, no grid/candidate selection, no temperature fit.',
              analysis='All examined307+113doses explicitly developmental. Wholebuilding leaveout diagnostics use no heldoutlabels in radius. Final frozen envelope uses all exposed public labels. Abstentions reported in denominator, not relabeled flat. Remaining proxy range is not calibrated heatW or temperatureK. Not conformal/distr-free coverage.',
              fresh='One fixed candidate,3newbuildingsx3knownweather,9cases. Classsetcoverage>=.95 globally/eachavailablebuilding/window; decisivecoverage>=.6 global/.4group; active AND flat decisive recall>=.7 global; selectiveaccuracy>=.95; active>=3states/2buildings,>=10flat,all3buildings/bothwindows. No gating relaxation, no automaticcontroller.',created_at=time.time())
    write(OUT/'development_protocol.json',plan)
    arrays=[]
    for path in paths:
        a=np.load(path);ids=np.array([f'{c}@{i}@{n}' for c,i,n in zip(a['case'],a['origin'],a['arm'])]);keys=sorted(set(ids));first=[np.flatnonzero(ids==k)[0] for k in keys]
        arrays.append((a['x'][first],np.array([max(abs(a['y'][ids==k]))>1e-4 for k in keys]),a['building'][first],np.array(keys)))
    x,y,b,ids=[np.concatenate([v[j] for v in arrays]) for j in range(4)];assert len(set(ids))==len(ids)==420
    final=calibrate(x,y,b);lobo={};outputs=[]
    for building in sorted(set(b)):
        train=b!=building;m=calibrate(x[train],y[train],b[train]);pred=[envelope(v,m['radius']) for v in x[~train]]
        lobo[str(building)]=dict(model=m,metrics=metrics(y[~train],pred));outputs.extend((str(k),o) for k,o in zip(ids[~train],pred))
    final.update(development_protocol_sha256=sha(OUT/'development_protocol.json'),training_buildings=sorted(set(b)),training_doses=len(y),input_sha256=plan['inputs'])
    write(OUT/'model.json',final)
    write(OUT/'development_review.json',dict(status='complete_verified',model_sha256=sha(OUT/'model.json'),lobo=lobo,lobo_predictions=dict(outputs),scope=plan['analysis']))
    write(OUT/'model_lock.json',dict(model_sha256=sha(OUT/'model.json'),development_review_sha256=sha(OUT/'development_review.json'),protocol_sha256=sha(OUT/'development_protocol.json'),locked_before_fresh_generation=True))
    print('PUBLIC_HEADROOM_LOCKED',json.dumps(final));print('LOBO',json.dumps({k:v['metrics'] for k,v in lobo.items()}))
if __name__=='__main__':main()

"""One fixed hybrid hypothesis on saved causal forecasts; no simulator/control edits."""
import json
from pathlib import Path
import numpy as np
from run_round2_room_dynamics import REPO,OUT as OLD,CASES,sha,write
from replay_round2_forecast_regimes import OUT as REGIMES
from round2_hybrid_forecast import one_step,trajectory,damped_path,simple_mask

OUT=REPO/'experiments/round2/analysis/hybrid_forecast'


def plan():
    sources={n:sha(REPO/'reports/scripts'/n) for n in ('round2_hybrid_forecast.py','run_round2_hybrid_forecast.py','review_round2_hybrid_forecast.py')}
    return dict(cases=CASES,sources=sources,original_review_sha256=sha(OLD/'verified_review.json'),regime_review_sha256=sha(REGIMES/'verified_review.json'),
        rule='One fixed composition, no parameter search. Positive current global occupancy AND steady previous-command fan state(off/on): simplelinear one-step. Otherwise unchangedARX. Six-step background: same mask held at issue time, trend decays .5 per step, h=2..7 including sensor-age compensation. AddARX(candidate)-ARX(constantV12) under each candidate. Outside mask useARX exactly.',
        evidence='Four exposed2016-step training prefixes. Design informed by earlier regime diagnostics; not independent confirmation. Existing online/past-input predictor outputs only. Targets and branch outcomes used solely by evaluation.',
        comparators=['persistence','linear','legacy','dynamic','damped'],
        gates='Same5%pooled overall/occupied one-step and30minendpoint improvement requirements, <=1%per-case overall and<=5%per-case endpoint regression; comparator includes originalARX and dampedtrend in addition to original3. At least2informative action cases>=.02K. Full finite coverage. Original failed gate/artifacts unchanged.',
        scope='Forecast screening only; no learned control, reward change, comfort claim, notebook or independent generalization.')


def main():
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'protocol.json';protocol=plan()
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Locked hybrid protocol/source differs')
    if not p.exists():write(p,protocol)
    for case in CASES:
        key='__'.join(case);meta=json.loads((OLD/(key+'.json')).read_text());rm=json.loads((REGIMES/(key+'.json')).read_text())
        if meta['arrays_sha256']!=sha(OLD/(key+'.npz')) or rm['arrays_sha256']!=sha(REGIMES/(key+'.npz')):raise ValueError('Input hashes differ')
        if rm['original_arrays_sha256']!=meta['arrays_sha256'] or rm['status']!='complete_exact_replay':raise ValueError('Unverified telemetry replay')
        with np.load(OLD/(key+'.npz'),allow_pickle=False) as z,np.load(REGIMES/(key+'.npz'),allow_pickle=False) as r:
            predictions=z['predictions'];fan=r['fan_state'];occ=z['occupied'];index=z['index']
            if not np.array_equal(index,r['index']):raise ValueError('Telemetry timing differs')
            hybrid=np.array([one_step(p,f,o) for p,f,o in zip(predictions,fan,occ)])
            simple=np.array([simple_mask(f,o) for f,o in zip(fan,occ)])
            np.savez_compressed(OUT/(key+'.npz'),index=index,hybrid=hybrid,simple_mask=simple)
            checkpoint=np.flatnonzero(index==meta['branches']['index'])
            if len(checkpoint)!=1:raise ValueError('Missing branch checkpoint')
            i=int(checkpoint[0]);temperature=predictions[i,0];trend=predictions[i,1]-temperature
            trials=meta['branches']['trials'];ref=np.asarray(trials[0]['forecasts']['dynamic']);branches=[]
            for trial in trials:
                candidate=np.asarray(trial['forecasts']['dynamic'])
                point=trajectory(temperature,trend,ref,candidate,fan[i],occ[i])
                if not np.isfinite(point).all():raise ValueError('Invalid raw hybrid forecast')
                branches.append(dict(name=trial['name'],hybrid=point.tolist(),damped=damped_path(temperature,trend,np.arange(2,8)).tolist()))
            baseline=np.asarray(branches[0]['hybrid'])
            for trial,b in zip(trials,branches):
                if not np.allclose(np.asarray(b['hybrid'])-baseline,np.asarray(trial['forecasts']['dynamic'])-ref,atol=1e-12,rtol=0):raise ValueError('Learned action-response contrast changed')
            write(OUT/(key+'.json'),dict(status='complete',protocol_sha256=sha(p),original_arrays_sha256=meta['arrays_sha256'],
                regimes_arrays_sha256=rm['arrays_sha256'],arrays_sha256=sha(OUT/(key+'.npz')),branches=branches,
                branch_simple_regions=int(simple[i].sum()),branch_regions=len(simple[i])))
    print('HYBRID_FIXED_COMPOSITION_COMPLETE')


if __name__=='__main__':main()

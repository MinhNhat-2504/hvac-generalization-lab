"""Existing public-temperature traces only; no new simulation or zone-occupancy guess."""
import json,re
from pathlib import Path
import numpy as np
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/comfort_slack_20261205'
def stats(x):
    x=np.asarray(x);return dict(count=int(x.size),quantiles_K=dict(zip(['p05','p25','p50','p75','p95'],map(float,np.quantile(x,[.05,.25,.5,.75,.95])))),fraction_over_1K=float(np.mean(x>1)),fraction_negative=float(np.mean(x<0))) if x.size else dict(count=0)
def main():
    results=[]
    for path in sorted((b.REPO/'experiments/round2/analysis/thermal_inputs').glob('*.npz')):
        building,weather=path.stem.split('__');cfg=(b.ROOT/'smart_buildings/training_scenarios'/building/weather/'config.gin').read_text()
        low,high=[float(re.search(n+r'\s*=\s*([\d.]+)',cfg).group(1)) for n in ('heating_setpoint_day','cooling_setpoint_day')]
        receipt=b.read(path.with_suffix('.json'));assert b.sha(path)==receipt['arrays_sha256']
        with np.load(path,allow_pickle=False) as d:
            t=d['temperature'];stratum=d['stratum'];mask=stratum[:,:,2]>0
            # The stratum headcount is global, not a per-zone presence label.
            lower=t-low;upper=high-t;nearest=np.minimum(lower,upper)
            results.append(dict(building=building,weather=weather,climate=weather.split('_')[0],frames=len(t),band_K=[low,high],trace_sha256=b.sha(path),lower=stats(lower[mask]),upper=stats(upper[mask]),nearest=stats(nearest[mask]),heating_proxy=stats(lower[mask&(d['raw'][:,:,1]>0)])))
    b.write(OUT/'review.json',dict(status='complete_existing_subset',cases=results,coverage='4 exposed 1151-frame prefixes, 2 buildings, Denver/Phoenix only. All zones while building headcount>0; NOT occupant-weighted comfort slack, NOT actual post-step temperatures. Do not extrapolate to30full cases or5climates.',missing='30full scalar traces do not contain zone temperatures. Need read-only zone telemetry in future scheduled evaluation to cover all climates; no replay opened here.',interpretation='Low mean comfort loss does not establish excess conditioning. Slack is descriptive, not attainable energy savings or safe edge-control proof.'))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()

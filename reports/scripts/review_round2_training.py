"""Post-run paired audit; preserve frozen measurements and simulator sources."""
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO/'experiments/round2/baselines_20261202_v2'


def mornings(rows, naive, zone):
    days = {}
    for row in rows:
        epoch = float(row['epoch'])
        # A naive simulator clock is interpreted as its own calendar clock,
        # as in MorningAccumulator; do not apply the metadata timezone twice.
        clock = datetime.fromtimestamp(epoch, timezone.utc)
        if not naive:
            clock = clock.astimezone(ZoneInfo(zone))
        day = clock.date().isoformat()
        if day not in days and float(row['occupancy']) > 0:
            days[day] = dict(first_epoch=epoch, values=[], occupied_steps=0)
        if day not in days or not 0 <= epoch-days[day]['first_epoch'] < 7200:
            continue
        days[day]['values'].append(float(row['comfort']))
        days[day]['occupied_steps'] += int(float(row['occupancy']) > 0)
    return {day:dict(first_epoch=d['first_epoch'], steps=len(d['values']),
                     occupied_steps=d['occupied_steps'], mean=statistics.mean(d['values']))
            for day,d in days.items()}


def compare(a, b):
    if set(a) != set(b):
        raise ValueError('Morning dates differ')
    out = []
    for day,x in a.items():
        y = b[day]
        if any(x[k] != y[k] for k in ('first_epoch', 'steps', 'occupied_steps')):
            raise ValueError('Morning exposure differs')
        delta = y['mean']-x['mean']
        tolerance = max(1e-6, .001*abs(x['mean']))
        out.append(dict(day=day, reference=x['mean'], candidate=y['mean'], delta=delta,
                        failed=delta>tolerance, tolerance=tolerance, steps=x['steps']))
    return out


def percentile(values, q):
    a = sorted(values)
    if not a:
        return None
    position = (len(a)-1)*q
    low = int(position)
    return a[low]+(a[min(low+1,len(a)-1)]-a[low])*(position-low)


def main():
    spec = importlib.util.spec_from_file_location('frozen_runner', ROOT/'run_round2_baselines.py')
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    manifest = r.check(ROOT)
    records = {}
    for task in manifest['stages']['training']:
        result = r.verify_result(ROOT, 'training', task)
        path = ROOT/'results/training'/(r.job_key(task)+'.csv')
        with path.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        gin = ROOT/'smart_buildings/training_scenarios'/task['building']/task['weather']/'config.gin'
        text = gin.read_text(encoding='utf-8')
        start = re.search(r"^start_timestamp\s*=\s*['\"]([^'\"]+)", text, re.M).group(1)
        naive = datetime.fromisoformat(start).tzinfo is None
        # Pinned to_timestamp performs pd.Timestamp(date_str), without localization.
        occupied = [float(x['comfort']) for x in rows if float(x['occupancy']) > 0]
        records[task['building'],task['weather'],task['policy']] = dict(
            means={k:statistics.mean(float(x[k]) for x in rows) for k in ('comfort','energy','carbon')},
            loss=result['loss'], rows=rows, naive_clock=naive,
            mornings=mornings(rows,naive,result['timezone']),
            occupied_p95=percentile(occupied,.95),
            worst5_mean=statistics.mean(sorted(occupied)[-max(1,math.ceil(.05*len(occupied))):]))
    pairs = []
    for building,weather in sorted({(b,w) for b,w,_ in records}):
        a,b = (records[building,weather,p] for p in ('V10','V12'))
        if any(x['epoch']!=y['epoch'] or x['occupancy']!=y['occupancy'] for x,y in zip(a['rows'],b['rows'])):
            raise ValueError('Paired clocks or occupancy differ')
        ms = compare(a['mornings'], b['mornings'])
        means = {p:dict(loss=d['loss'],**d['means']) for p,d in (('V10',a),('V12',b))}
        pairs.append(dict(building=building, weather=weather, means=means,
                          delta={k:means['V12'][k]-means['V10'][k] for k in means['V10']},
                          mornings=ms, morning_failures=sum(x['failed'] for x in ms),
                          occupied_tail={p:dict(p95=d['occupied_p95'],worst5_mean=d['worst5_mean'])
                                         for p,d in (('V10',a),('V12',b))}))
    means = {p:{k:statistics.mean(d['means'][p][k] for d in pairs)
                for k in ('loss','comfort','energy','carbon')} for p in ('V10','V12')}
    deltas = {k:100*(means['V12'][k]/means['V10'][k]-1) for k in means['V10']}
    failures = [dict(building=d['building'],weather=d['weather'],**m)
                for d in pairs for m in d['mornings'] if m['failed']]
    failures.sort(key=lambda x:x['delta'], reverse=True)
    group = {}
    for building in sorted({d['building'] for d in pairs}):
        cases = [d for d in pairs if d['building']==building]
        group[building] = dict(mornings=sum(len(d['mornings']) for d in cases),
                               failures=sum(d['morning_failures'] for d in cases),
                               loss_delta=statistics.mean(d['delta']['loss'] for d in cases),
                               comfort_delta=statistics.mean(d['delta']['comfort'] for d in cases))
    summary = dict(status='complete_verified', manifest_sha256=r.digest(ROOT/'manifest.json'),
                   means=means, V12_change_percent=deltas, pairs=pairs, by_building=group,
                   mornings=sum(len(d['mornings']) for d in pairs),
                   partial_mornings=sum(m['steps']<24 for d in pairs for m in d['mornings']),
                   failed_mornings=len(failures), failures=failures,
                   failure_delta_quantiles={str(q):percentile([x['delta'] for x in failures],q) for q in (.5,.9,.95,1.)},
                   methodology='First 7200 seconds after first positive occupancy per simulator-calendar day; weighted comfort averaged over all window steps. Failure delta > max(1e-6, .001*abs(reference)). Same MorningAccumulator definition. Naive clocks retained without timezone conversion; paired exact clocks/occupancy required.',
                   scope='All30 exposed training scenarios on6 buildings; not hidden Kaggle score, independent confirmation, safety certification or deployment recommendation.')
    out = REPO/'experiments/round2/analysis/training_review'
    r.write(out/'review.json',summary)
    lines = ['# Round Two training: V12 versus V10', '', summary['scope'], '',
             '| Metric | V10 | V12 | Change |','|---|---:|---:|---:|']
    for k in means['V10']:
        lines.append(f'| {k} | {means["V10"][k]:.8f} | {means["V12"][k]:.8f} | {deltas[k]:+.2f}% |')
    lines += ['',f'Morning regressions: {len(failures)}/{summary["mornings"]}; partial windows: {summary["partial_mornings"]}.',
              '',summary['methodology'],'','| Building | Loss delta | Comfort delta | Failed mornings |','|---|---:|---:|---:|']
    for k,v in group.items():
        lines.append(f'| {k} | {v["loss_delta"]:+.8f} | {v["comfort_delta"]:+.8f} | {v["failures"]}/{v["mornings"]} |')
    lines += ['','## Largest morning regressions','','| Building/weather/day | V10 | V12 | Absolute increase |','|---|---:|---:|---:|']
    for f in failures[:10]:
        lines.append(f'| {f["building"]}/{f["weather"]}/{f["day"]} | {f["reference"]:.8f} | {f["candidate"]:.8f} | {f["delta"]:.8f} |')
    (out/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('pairs','failures')},indent=2))


if __name__=='__main__':
    main()

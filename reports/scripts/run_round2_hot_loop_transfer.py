"""Audited 27-case transfer and offline device/runtime accounting for hot_loop_full."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import energy_campaign_worker as worker
import run_public_benchmark as benchmark

ROOT = worker.REPO / 'experiments/round2'
BENCH = ROOT / 'public_benchmark_20261206'
H3 = ROOT / 'v13cand_h3_confirm_20261206'
OUT = ROOT / 'hot_loop_transfer_20261207'
ARM = 'hot_loop_full'
DEPLOYMENT = 'holdout_deployment_gate_20261204'


def verified_trace(path):
    receipt = worker.read(path.with_suffix('.json'))
    assert receipt['steps'] == 8640
    assert worker.sha(path) == receipt['trace_sha256']
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8640
    return receipt, rows


def task_for(case):
    return dict(case, group='bench', arm='nb', steps=8640)


def prepare():
    original = worker.read(BENCH / 'plan.json')
    assert worker.read(BENCH / 'status.json')['completed'] == 40
    cases = worker.read(H3 / 'plan.json')['cases']
    assert len(cases) == len({(c['building'], c['weather']) for c in cases}) == 27
    references = {}
    for case in cases:
        identity = case['building'] + '__' + case['weather']
        if case['scenarios'].endswith('/' + DEPLOYMENT):
            path = ROOT / 'energy_campaign_20261205/jobs' / ('B_exposed_regression__' + identity + '__V12.csv')
        else:
            path = H3 / 'v12_reference/jobs' / ('screen__' + identity + '__V12.csv')
        receipt, _ = verified_trace(path)
        assert all(receipt['task'][k] == case[k] for k in ('building', 'weather', 'scenarios'))
        references[identity] = dict(path=path.relative_to(worker.REPO).as_posix(), sha256=receipt['trace_sha256'])
    model = original['models'][ARM]
    assert worker.sha(worker.REPO / model['path']) == model['sha256']
    plan = dict(models={ARM: model}, cases=cases, references=references,
                source_hashes={p.name: worker.sha(p) for p in (Path(__file__), Path(worker.__file__), Path(benchmark.__file__))},
                scope='Same 27 generated-geometry cases as H3, known weather, exact public notebook, no tuning. Report all episodes, separate pooled, per-weather and tails.')
    path = OUT / 'plan.json'
    if path.exists():
        assert worker.read(path) == plan
    else:
        worker.write(path, plan)


def report():
    plan = worker.read(OUT / 'plan.json')
    results = []
    for case in plan['cases']:
        path = OUT / ARM / 'jobs' / (worker.key(task_for(case)) + '.csv')
        if not path.with_suffix('.json').exists():
            continue
        ref = plan['references'][case['building'] + '__' + case['weather']]
        reference_path = worker.REPO / ref['path']
        assert worker.sha(reference_path) == ref['sha256']
        meta, rows = verified_trace(path)
        _, baseline = verified_trace(reference_path)
        assert all(float(x['epoch']) == float(y['epoch']) and float(x['occupancy']) == float(y['occupancy']) for x,y in zip(rows,baseline))
        loss = -sum(float(x['reward']) for x in rows)
        baseline_loss = -sum(float(x['reward']) for x in baseline)
        results.append(dict(case=case, loss=loss, v12=baseline_loss, change_pct=100*(loss/baseline_loss-1),
                            comfort_delta=sum(float(x['comfort'])-float(y['comfort']) for x,y in zip(rows,baseline)),
                            seconds=meta['seconds'], controller_seconds=meta['controller_seconds']))
    groups = {'all': results}
    for key in ('weather', 'scenarios'):
        for label in sorted({x['case'][key] for x in results}):
            groups[label] = [x for x in results if x['case'][key] == label]
    summary = {key: dict(n=len(group), pooled_change_pct=100*(sum(x['loss'] for x in group)/sum(x['v12'] for x in group)-1),
                         worst_case=max(group,key=lambda x:x['change_pct']), over_5pct=sum(x['change_pct']>5 for x in group))
               for key,group in groups.items() if group}
    worker.write(OUT/'review.json', dict(status='complete_verified' if len(results)==27 else 'partial',
                                       completed=len(results), total=27, summary=summary, cases=results))


def account():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plan = worker.read(BENCH / 'plan.json')
    results, runtime = [], []
    components = worker.COMPONENTS
    for case in plan['cases']:
        for arm in (ARM, 'V12'):
            task = dict(case, group='bench', arm='V12' if arm=='V12' else 'nb', steps=8640)
            meta, rows = verified_trace(BENCH / arm / 'jobs' / (worker.key(task)+'.csv'))
            if arm == ARM:
                runtime.append(dict(case=case, seconds=meta['seconds'], controller_seconds=meta['controller_seconds']))
            if not case['weather'].startswith('fairbanks_'):
                continue
            for x in rows:
                results.append(dict(building=case['building'], weather=case['weather'], arm=arm,
                    hour=int(x['hour']), occupied=int(float(x['occupancy'])>0), comfort=float(x['comfort']),
                    **{k:float(x[k+'_weighted_energy'])+float(x[k+'_weighted_carbon']) for k in components},
                    **{k+'_kwh':float(x[k+'_kwh']) for k in components}))
    groups = {}
    for row in results:
        key = tuple(row[k] for k in ('building','weather','arm','hour','occupied'))
        total = groups.setdefault(key, dict(steps=0, **{k:0. for k in ('comfort', *components, *(c+'_kwh' for c in components))}))
        total['steps'] += 1
        for k in total.keys()-{'steps'}:
            total[k] += row[k]
    records = [dict(zip(('building','weather','arm','hour','occupied'), key), **value) for key,value in sorted(groups.items())]
    OUT.mkdir(exist_ok=True)
    with (OUT/'fairbanks_hour_device.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(2,2, figsize=(9,5), sharex=True, sharey='row', layout='constrained')
    totals = []
    for ax, (weather, arm) in zip(axes.flat, [(w,a) for w in ('fairbanks_1','fairbanks_8') for a in ('V12',ARM)]):
        subset = [x for x in records if x['weather']==weather and x['arm']==arm]
        fields = ('comfort', *components)
        totals.append(dict(weather=weather, arm=arm, **{k:sum(x[k] for x in subset) for k in fields}))
        hourly = [[sum(x[k] for x in subset if x['hour']==h)/8640 for h in range(24)] for k in fields]
        ax.stackplot(range(24), hourly, labels=fields, alpha=.85)
        ax.set(title=f'{weather} / {arm}', ylabel='Episode mean loss contribution')
    axes[1,0].set_xlabel('Local hour')
    axes[1,1].set_xlabel('Local hour')
    axes[0,0].legend(fontsize=7, loc='upper left')
    fig.savefig(OUT/'fairbanks_hour_device.pdf')
    plt.close(fig)
    worker.write(OUT/'fairbanks_summary.json', dict(cases=totals, scope='Sum of weighted loss by device and comfort over two exposed episodes per policy. Accounting, no intervention.'))
    times = np.array([x['seconds'] for x in runtime])
    control = np.array([x['controller_seconds'] for x in runtime])
    worker.write(OUT/'runtime_local.json',dict(cases=runtime, mean_episode_seconds=float(times.mean()),
        controller_ms_per_step=float(control.mean()*1000/8640), total_local_hours=float(times.sum()/3600),
        projected_27_serial_local_hours=float(times.mean()*27/3600), cpu_limit_hours=9,
        scope='Measured local simulation loop including metering; excludes Kaggle startup/server. Projection uses training runtimes, not hidden case count or verified Kaggle timing.'))
    print(totals)
    print('Local mean episode',times.mean(),'controller ms/step',control.mean()*1000/8640)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', choices=('prepare','run','review','account'))
    parser.add_argument('--task', type=Path)
    args = parser.parse_args()
    benchmark.OUT = OUT
    benchmark.STUB = OUT / 'stub'
    benchmark.SCRIPT = Path(__file__).resolve()
    if args.task:
        benchmark.worker(args.task.resolve())
    elif args.command == 'prepare':
        prepare()
    elif args.command == 'account':
        account()
    elif args.command == 'review':
        report()
    else:
        import fcntl
        with (OUT/'scheduler.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare()
            benchmark.run(False, workers=3)
            report()


if __name__ == '__main__':
    main()


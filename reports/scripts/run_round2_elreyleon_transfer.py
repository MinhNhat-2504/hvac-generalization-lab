"""27-case new-building transfer of the unchanged public elreyleon notebook vs hot_loop_full (and K4-2).

Same 27 generated-geometry cases as hot_loop_transfer_20261207 and the K4-2 newbuilding stage.
Notebook code is the reviewed file frozen in public_rescan_20261208/plan.json; workers run under `unshare -rn`.
Criteria are fixed before any rollout: pooled change vs hot_loop_full <= -1% and every case <= +3%.
"""
import argparse
import fcntl
from pathlib import Path

import run_public_benchmark as benchmark
import run_round2_public_rescan as rescan

worker = benchmark.b
ROOT = worker.REPO / 'experiments/round2'
OUT = ROOT / 'elreyleon_transfer_20261208'
TRANSFER = ROOT / 'hot_loop_transfer_20261207'
K4 = ROOT / 'k4_needed_early_soon_20261207'
ARM = 'elreyleon'
CRITERIA = dict(pooled_change_pct_max=-1.0, case_change_pct_max=3.0)


def task_for(case):
    return dict(case, group='bench', arm='nb', steps=8640)


def lock():
    rescan_plan = worker.read(rescan.OUT / 'plan.json')
    model = rescan_plan['models'][ARM]
    assert worker.sha(worker.REPO / model['path']) == model['sha256']
    cases = worker.read(TRANSFER / 'plan.json')['cases']
    assert len(cases) == 27
    plan = dict(models={ARM: model}, cases=cases, criteria=CRITERIA,
                rescan_plan_sha256=worker.sha(rescan.OUT / 'plan.json'),
                transfer_plan_sha256=worker.sha(TRANSFER / 'plan.json'),
                sources={p.name: worker.sha(p) for p in (Path(__file__), Path(rescan.__file__),
                                                        Path(benchmark.__file__), Path(worker.__file__))},
                designed_after='10-case rescan (exposed); these 27 cases not yet run for elreyleon',
                scope='Unchanged public notebook, generated geometry, known weather. Paired vs hot_loop_full traces.')
    path = OUT / 'plan.json'
    if path.exists():
        assert worker.read(path) == plan, 'locked plan or sources changed'
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, plan)
    return plan


def review(plan):
    k4 = {(r['building'], r['weather']): r for r in worker.read(K4 / 'review.json')['newbuilding']['cases']}
    rows = []
    for case in plan['cases']:
        key = worker.key(task_for(case)) + '.json'
        fp, ref = OUT / ARM / 'jobs' / key, TRANSFER / 'hot_loop_full' / 'jobs' / key
        if not fp.exists():
            continue
        r, h = worker.read(fp), worker.read(ref)
        for x, p in ((r, fp), (h, ref)):
            assert x['status'] == 'complete_verified' and worker.sha(p.with_suffix('.csv')) == x['trace_sha256']
        loss, base = r['means']['loss'], h['means']['loss']
        k = k4.get((case['building'], case['weather']))
        rows.append(dict(building=case['building'], weather=case['weather'], loss=loss, hot_loop=base,
                         change_pct=100 * (loss / base - 1),
                         comfort_delta=r['means']['comfort'] - h['means']['comfort'],
                         k4=k and k['loss'] / 8640))
    out = dict(completed=len(rows), total=len(plan['cases']), criteria=CRITERIA, cases=rows)
    if rows:
        tot = lambda f, g=rows: sum(x[f] for x in g)
        out['pooled_change_pct'] = 100 * (tot('loss') / tot('hot_loop') - 1)
        out['worst'] = max(rows, key=lambda x: x['change_pct'])
        if all(x['k4'] for x in rows):
            out['pooled_change_vs_k4_pct'] = 100 * (tot('loss') / tot('k4') - 1)
        out['by_climate'] = {c: dict(n=len(g), change_pct=100 * (tot('loss', g) / tot('hot_loop', g) - 1))
                             for c in sorted({x['weather'].split('_')[0] for x in rows})
                             for g in [[x for x in rows if x['weather'].startswith(c)]]}
        out['passed'] = (len(rows) == len(plan['cases'])
                         and out['pooled_change_pct'] <= CRITERIA['pooled_change_pct_max']
                         and out['worst']['change_pct'] <= CRITERIA['case_change_pct_max'])
    worker.write(OUT / 'review.json', out)
    print({k: v for k, v in out.items() if k != 'cases'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', choices=('lock', 'run', 'review'))
    parser.add_argument('--task', type=Path)
    args = parser.parse_args()
    benchmark.OUT, benchmark.STUB, benchmark.SCRIPT = OUT, OUT / 'stub', Path(__file__).resolve()
    if args.task:
        benchmark.load_notebook_policy = rescan.load_policy
        benchmark.worker(args.task.resolve())
    elif args.command == 'lock':
        lock()
    elif args.command == 'review':
        review(worker.read(OUT / 'plan.json'))
    elif args.command == 'run':
        with (OUT / 'scheduler.lock').open('a+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = lock()
            benchmark.run(smoke=True, workers=1)
            benchmark.run(smoke=False, workers=3)
            review(plan)


if __name__ == '__main__':
    main()

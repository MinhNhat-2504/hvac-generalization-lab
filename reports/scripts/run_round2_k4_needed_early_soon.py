"""K4-2 'needed early soon' (k4_needed_early_soon.py) versus the frozen public hot_loop_full, locked two-stage evaluation.

  python run_round2_k4_needed_early_soon.py lock     # writes protocol.json (hashes + criteria); refuses to change it later
  python run_round2_k4_needed_early_soon.py smoke    # 48-step integration on gate case 1
  python run_round2_k4_needed_early_soon.py run      # stage 1 gate (10 training cases); stage 2 (27 new-building cases) only if stage 1 passes
  python run_round2_k4_needed_early_soon.py review   # rewrites review.json from finished jobs

References are the already verified hot_loop_full traces (public_benchmark_20261206 for the gate, hot_loop_transfer_20261207
for new buildings), same simulator, worker and seed. No upload, no submission."""
import argparse
import csv
import sys
from pathlib import Path

import energy_campaign_worker as worker
import run_public_benchmark as benchmark
import k4_needed_early_soon as k4_early_soon

ROOT = worker.REPO / 'experiments/round2'
OUT = ROOT / 'k4_needed_early_soon_20261207'
BENCH = ROOT / 'public_benchmark_20261206'
TRANSFER = ROOT / 'hot_loop_transfer_20261207'
ARM = 'k4_needed_early_soon'
BASE = 'hot_loop_full'
CRITERIA = dict(pooled_change_pct_max=-1.0, case_change_pct_max=3.0,
                rule='pooled summed-loss change vs frozen hot_loop_full <= -1% AND every case <= +3%; stage 2 only if stage 1 passes')


def task_for(case, arm_label='nb'):
    return dict(case, group='bench', arm=arm_label, steps=8640)


def stages():
    gate = worker.read(BENCH / 'plan.json')['cases']
    new = worker.read(TRANSFER / 'plan.json')['cases']
    return {'gate': (gate, BENCH / BASE / 'jobs'), 'newbuilding': (new, TRANSFER / BASE / 'jobs')}


def protocol():
    base = worker.read(BENCH / 'plan.json')['models'][BASE]
    return dict(candidate='K4-2 needed early soon: K4-1 early flag only on the working morning after a cold arrival (>= COLD_FRACTION zones below comfort low ARRIVAL_CHECK_STEPS after window start); base policy unchanged',
                arrival_check_steps=k4_early_soon.ARRIVAL_CHECK_STEPS, cold_fraction=k4_early_soon.COLD_FRACTION,
                designed_after='K4-1 gate result (exposed 10 gate cases); stage 2 new-building cases not run for K4-1',
                extra_hours=k4_early_soon.EXTRA_HOURS, base_model=base,
                source_sha256={p.name: worker.sha(p) for p in (Path(k4_early_soon.__file__), Path(__file__),
                                                              Path(worker.__file__), Path(benchmark.__file__))},
                criteria=CRITERIA, stages={k: [dict(building=c['building'], weather=c['weather']) for c in v[0]] for k, v in stages().items()})


def check_lock():
    p = OUT / 'protocol.json'
    assert p.exists(), 'run lock first'
    locked = worker.read(p); locked.pop('locked_at')
    assert locked == protocol(), 'protocol or sources changed after lock'


def setup(stage):
    root = OUT / stage
    benchmark.OUT, benchmark.STUB, benchmark.SCRIPT = root, OUT / 'stub', Path(__file__).resolve()
    original = benchmark.load_notebook_policy
    benchmark.load_notebook_policy = lambda path: k4_early_soon.make_early_soon(original(path))

    class Counted(benchmark.Wrapped):
        def get_action(self, obs):
            action = self.inner.get_action(obs)
            self.changed_steps = self.inner.early_soon_steps
            return action
    benchmark.Wrapped = Counted
    return root


def write_plan(stage):
    cases, _ = stages()[stage]
    plan = dict(models={ARM: protocol()['base_model']}, cases=cases, stage=stage)
    p = OUT / stage / 'plan.json'
    if p.exists():
        assert worker.read(p) == plan
    else:
        worker.write(p, plan)


def trace(path):
    receipt = worker.read(path.with_suffix('.json'))
    assert worker.sha(path) == receipt['trace_sha256'] and receipt['steps'] == 8640
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8640
    return receipt, rows


def review_stage(stage):
    cases, refdir = stages()[stage]
    out = []
    for case in cases:
        k = worker.key(task_for(case))
        p = OUT / stage / ARM / 'jobs' / (k + '.csv')
        if not p.with_suffix('.json').exists():
            continue
        meta, rows = trace(p)
        _, ref = trace(refdir / (k + '.csv'))
        assert all(float(x['epoch']) == float(y['epoch']) and float(x['occupancy']) == float(y['occupancy']) for x, y in zip(rows, ref))
        tot = lambda rs, c: sum(float(x[c]) for x in rs)
        loss, base = -tot(rows, 'reward'), -tot(ref, 'reward')
        gas = lambda rs: sum(float(x['boiler_gas_weighted_energy']) + float(x['boiler_gas_weighted_carbon']) for x in rs)
        out.append(dict(building=case['building'], weather=case['weather'], loss=loss, base=base, change_pct=100 * (loss / base - 1),
                        comfort_delta=tot(rows, 'comfort') - tot(ref, 'comfort'), gas_delta=gas(rows) - gas(ref),
                        early_soon_steps=meta['policy_counts']['changed_steps']))
    done = len(out) == len(cases)
    summary = None
    if out:
        pooled = 100 * (sum(x['loss'] for x in out) / sum(x['base'] for x in out) - 1)
        worst = max(out, key=lambda x: x['change_pct'])
        weather = {}
        for w in sorted({x['weather'].rsplit('_', 1)[0] for x in out}):
            g = [x for x in out if x['weather'].startswith(w + '_')]
            weather[w] = dict(n=len(g), pooled_change_pct=100 * (sum(x['loss'] for x in g) / sum(x['base'] for x in g) - 1),
                              comfort_delta=sum(x['comfort_delta'] for x in g), gas_delta=sum(x['gas_delta'] for x in g))
        summary = dict(pooled_change_pct=pooled, worst=worst, by_climate=weather,
                       passed=(done and pooled <= CRITERIA['pooled_change_pct_max'] and worst['change_pct'] <= CRITERIA['case_change_pct_max']) if done else None)
    return dict(stage=stage, completed=len(out), total=len(cases), summary=summary, cases=out)


def review():
    r = {s: review_stage(s) for s in ('gate', 'newbuilding')}
    worker.write(OUT / 'review.json', r)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', nargs='?', choices=('lock', 'smoke', 'run', 'review'))
    ap.add_argument('--task', type=Path)
    a = ap.parse_args()
    if a.task:
        stage = a.task.resolve().parent.parent.parent.name
        setup(stage); check_lock(); benchmark.worker(a.task.resolve()); return
    if a.command == 'lock':
        p = OUT / 'protocol.json'
        if p.exists():
            check_lock(); print('already locked, unchanged'); return
        import time
        worker.write(p, dict(protocol(), locked_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        print('locked'); return
    check_lock()
    if a.command == 'review':
        print(review()); return
    if a.command == 'smoke':
        setup('gate'); write_plan('gate'); benchmark.run(True, workers=1); return
    import fcntl
    with (OUT / 'scheduler.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup('gate'); write_plan('gate'); benchmark.run(False, workers=4)
        r = review()
        print('gate', r['gate']['summary'], flush=True)
        if not r['gate']['summary']['passed']:
            print('STAGE 1 FAILED: stage 2 not run', flush=True); return
        benchmark.OUT = setup_root = OUT / 'newbuilding'
        write_plan('newbuilding'); benchmark.run(False, workers=4)
        print('newbuilding', review()['newbuilding']['summary'], flush=True)


if __name__ == '__main__':
    main()

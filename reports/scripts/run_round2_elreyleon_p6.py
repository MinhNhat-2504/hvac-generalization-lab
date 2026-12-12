"""P6 fresh-cohort confirmation of the elreyleon guard arm selected by the dev stage (elreyleon_guards_20261208).

Protocol locked 2026-12-08 before any dev-stage result was seen. Six new generated buildings (seeds from
2026120900, first six structurally valid in ascending order, no episode-based replacement) x three weather windows
never used by any elreyleon run: atlanta_5 (Jul-Aug, hot-humid), denver_2 (Feb-Apr, cold), minneapolis_7 (Sep-Oct,
shoulder). Arms: hot_loop_full (frozen penguin069), k4_2 (locked K4-2 on hot_loop_full), elreyleon (unchanged
public notebook), and the guard arm named in the dev review's 'selected' field (fixed once the dev stage completes).

Primary criteria for the guard arm (all required): pooled loss <= -1% vs hot_loop_full, every case <= +3% vs
hot_loop_full. Secondary (reported, not gating): pooled vs K4-2, pooled and worst vs unchanged elreyleon,
per-weather, leave-one-building-out.

Commands: lock | generate | run [--workers N] | --task ARM CASE_INDEX | review
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import elreyleon_guards as guards
import k4_needed_early_soon as k4_early_soon
import run_round2_elreyleon_guards as dev
import run_round2_k4_needed_early_soon as k4

worker, benchmark, rescan = dev.worker, dev.benchmark, dev.rescan
OUT = dev.ROOT / 'elreyleon_p6_20261208'
SCENARIOS = Path('smart_buildings/holdout_elreyleon_p6_20261208')
GENERATOR = worker.REPO / 'hvaclab/holdout.py'
SCRIPT = Path(__file__).resolve()
SEED_START = 2026120900
SEED_ATTEMPTS = 30
BUILDING_COUNT = 6
WEATHERS = ('atlanta_5', 'denver_2', 'minneapolis_7')
CRITERIA = dict(pooled_change_pct_max=-1.0, case_change_pct_max=3.0)


def protocol():
    dev_plan = worker.read(dev.OUT / 'plan.json')
    hot_loop = worker.read(k4.OUT / 'protocol.json')['base_model']
    assert worker.sha(worker.REPO / hot_loop['path']) == hot_loop['sha256']
    sources = (SCRIPT, GENERATOR, Path(guards.__file__), Path(dev.__file__), Path(k4_early_soon.__file__))
    weather = [worker.ROOT / 'smart_buildings/weather' / (w + '.yaml') for w in WEATHERS]
    return dict(
        dev_plan_sha256=worker.sha(dev.OUT / 'plan.json'), elreyleon=dev_plan['model'], hot_loop_full=hot_loop,
        sources={p.relative_to(worker.REPO).as_posix(): worker.sha(p) for p in sources},
        weather_inputs={p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in weather},
        manifest_sha256=worker.sha(worker.ROOT / 'manifest.json'),
        seed_start=SEED_START, seed_attempts=SEED_ATTEMPTS, buildings=BUILDING_COUNT, weather=list(WEATHERS),
        scenarios=SCENARIOS.as_posix(), steps=8640, reset_seed=20261202, criteria=CRITERIA,
        guard_arm='the dev review.json "selected" arm, read once the dev stage is complete; no other arm is run',
        selection='First six structurally valid seeds in ascending order. No episode-based replacement.',
        dev_results_seen_at_lock=False,
    )


def lock():
    path = OUT / 'protocol.json'
    expected = protocol()
    if path.exists():
        existing = worker.read(path)
        existing.pop('locked_at')
        assert existing == expected, 'P6 protocol or frozen inputs changed'
    else:
        assert not (dev.OUT / 'review.json').exists() or worker.read(dev.OUT / 'review.json')['status'] != 'complete'
        for root in {worker.REPO, worker.ROOT}:
            assert not (root / SCENARIOS).exists()
            stems = {p.stem for p in (root / 'smart_buildings').rglob('building_20261209*')}
            reserved = {f'building_{s}' for s in range(SEED_START, SEED_START + SEED_ATTEMPTS)}
            assert not stems.intersection(reserved), 'Seed already materialized'
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, dict(expected, locked_at=datetime.now(timezone.utc).isoformat()))
    return worker.sha(path)


def generate():
    protocol_hash = lock()
    receipt = OUT / 'cohort.json'
    if receipt.exists():
        return verify_cohort(protocol_hash)
    target = worker.ROOT / SCENARIOS
    started = OUT / 'generation_started.json'
    assert not started.exists() and not target.exists(), 'Inspect partial generation before resuming'
    worker.write(started, dict(protocol_sha256=protocol_hash))
    cwd = Path.cwd()
    try:
        os.chdir(worker.ROOT)
        sys.path.insert(0, str(worker.ROOT))
        helper = worker.load('p6_holdout', GENERATOR)
        buildings = helper.build_valid_set(SEED_START, BUILDING_COUNT, list(WEATHERS), SCENARIOS,
                                           max_attempts=SEED_ATTEMPTS)
    finally:
        os.chdir(cwd)
    assert len(buildings) == BUILDING_COUNT, 'Incomplete P6 cohort'
    cases = [dict(building=b, weather=w, scenarios=SCENARIOS.as_posix()) for b in buildings for w in WEATHERS]
    paths = [p for p in target.rglob('*') if p.is_file()]
    paths.extend(worker.ROOT / 'smart_buildings/buildings' / (b + '.yaml') for b in buildings)
    for case in cases:
        assert (target / case['building'] / case['weather'] / 'config.gin').is_file()
    files = {p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in sorted(paths)}
    worker.write(receipt, dict(protocol_sha256=protocol_hash, buildings=buildings, cases=cases, files=files))
    print('P6_COHORT_LOCKED', *buildings, flush=True)
    return cases


def verify_cohort(protocol_hash):
    cohort = worker.read(OUT / 'cohort.json')
    assert cohort['protocol_sha256'] == protocol_hash
    for name, digest in cohort['files'].items():
        assert worker.sha(worker.ROOT / name) == digest, name
    return cohort['cases']


def guard_arm():
    review = worker.read(dev.OUT / 'review.json')
    assert review['status'] == 'complete' and review['selected'] in guards.VARIANTS
    return review['selected']


def policy_class(arm, proto):
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    if arm in ('hot_loop_full', 'k4_2'):
        path = worker.REPO / proto['hot_loop_full']['path']
        assert worker.sha(path) == proto['hot_loop_full']['sha256']
        cls = benchmark.load_notebook_policy(path)
        return k4_early_soon.make_early_soon(cls) if arm == 'k4_2' else cls
    path = worker.REPO / proto['elreyleon']['path']
    assert worker.sha(path) == proto['elreyleon']['sha256']
    cls = rescan.load_policy(path)
    if arm == 'elreyleon':
        return cls
    assert arm == guard_arm()
    return guards.make(cls, guards.VARIANTS[arm])


def run_task(arm, index):
    proto = worker.read(OUT / 'protocol.json')
    cases = verify_cohort(worker.sha(OUT / 'protocol.json'))
    case = cases[index]
    out = OUT / arm / f"{case['building']}__{case['weather']}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cls = policy_class(arm, proto)
    os.chdir(worker.ROOT)
    sys.path.insert(0, str(worker.ROOT))
    from smart_buildings import evaluate as ev
    from numba import njit

    @njit
    def seed_numba(seed):
        np.random.seed(seed)

    random.seed(20261202)
    np.random.seed(20261202)
    seed_numba(20261202)
    folder = worker.ROOT / case['scenarios'] / case['building'] / case['weather']
    env = ev.load_hybrid_environment(folder / 'config.gin')
    spec = env.action_spec()
    policy = cls(ev.create_building_meta_data(env, folder), spec)
    obs, _ = env.reset()
    sums = dict(loss=0.0, comfort=0.0, energy_carbon=0.0)
    start = time.time()
    for _ in range(8640):
        valid = ev.validate_action(policy.get_action(obs), spec)
        obs, reward, done, truncated, _ = env.step(valid)
        assert not done and not truncated
        _, resp = env.get_reward_info_and_response()
        sums['loss'] -= float(reward)
        sums['comfort'] -= .6 * float(resp.normalized_productivity_regret)
        sums['energy_carbon'] += .2 * float(resp.normalized_energy_cost + resp.normalized_carbon_emission)
    stats = dict(getattr(policy, 'stats', {}))
    result = dict(status='complete_verified', arm=arm, case=case, steps=8640,
                  means={k: v / 8640 for k, v in sums.items()},
                  guarded_steps=int(stats.get('guarded_steps', 0)),
                  controller_errors=int(getattr(policy, 'controller_errors', 0)),
                  guard_stats=dict(getattr(policy, 'guard_stats', {})), seconds=time.time() - start,
                  protocol_sha256=worker.sha(OUT / 'protocol.json'))
    assert result['guarded_steps'] == 0 and result['controller_errors'] == 0, result
    worker.write(out, result)


def run(workers):
    cases = generate()
    arms = ['hot_loop_full', 'k4_2', 'elreyleon', guard_arm()]
    items = [(arm, i) for i in range(len(cases)) for arm in arms]
    active, done = [], set()
    while len(done) < len(items):
        for item in active[:]:
            code = item['p'].poll()
            if code is None:
                continue
            item['log'].close()
            active.remove(item)
            if code:
                for x in active:
                    x['p'].wait()
                raise RuntimeError(f'task failed {items[item["i"]]}')
            done.add(item['i'])
        for i, (arm, index) in enumerate(items):
            if i in done or any(x['i'] == i for x in active):
                continue
            c = cases[index]
            if (OUT / arm / f"{c['building']}__{c['weather']}.json").exists():
                done.add(i)
                continue
            if len(active) >= workers:
                break
            (OUT / 'logs').mkdir(parents=True, exist_ok=True)
            log = (OUT / 'logs' / f'{arm}__{index}.log').open('a')
            p = subprocess.Popen(['unshare', '-rn', sys.executable, '-u', str(SCRIPT), '--task', arm, str(index)],
                                 stdout=log, stderr=subprocess.STDOUT)
            active.append(dict(i=i, p=p, log=log))
        worker.write(OUT / 'status.json', dict(status='running', completed=len(done), total=len(items),
                                               updated_at=time.time()))
        if len(done) < len(items):
            time.sleep(10)
    worker.write(OUT / 'status.json', dict(status='complete_verified', completed=len(done), total=len(items)))
    review()


def review():
    cases = verify_cohort(worker.sha(OUT / 'protocol.json'))
    arm = guard_arm()
    rows = []
    for c in cases:
        name = f"{c['building']}__{c['weather']}.json"
        got = {a: worker.read(OUT / a / name)['means'] for a in ('hot_loop_full', 'k4_2', 'elreyleon', arm)
               if (OUT / a / name).exists()}
        if len(got) < 4:
            continue
        rows.append(dict(building=c['building'], weather=c['weather'], **{a: got[a]['loss'] for a in got},
                         comfort={a: got[a]['comfort'] for a in got},
                         change_pct=100 * (got[arm]['loss'] / got['hot_loop_full']['loss'] - 1),
                         elreyleon_change_pct=100 * (got['elreyleon']['loss'] / got['hot_loop_full']['loss'] - 1)))
    tot = lambda f, g: sum(x[f] for x in g)
    pooled = lambda a, b, g: 100 * (tot(a, g) / tot(b, g) - 1)
    out = dict(guard_arm=arm, completed=len(rows), total=len(cases), criteria=CRITERIA, cases=rows)
    if rows:
        out.update(
            pooled_vs_hot_loop_pct=pooled(arm, 'hot_loop_full', rows),
            pooled_vs_k4_2_pct=pooled(arm, 'k4_2', rows),
            pooled_vs_elreyleon_pct=pooled(arm, 'elreyleon', rows),
            elreyleon_pooled_vs_hot_loop_pct=pooled('elreyleon', 'hot_loop_full', rows),
            k4_2_pooled_vs_hot_loop_pct=pooled('k4_2', 'hot_loop_full', rows),
            worst=max(rows, key=lambda x: x['change_pct']),
            elreyleon_worst=max(rows, key=lambda x: x['elreyleon_change_pct']),
            by_weather={w: {a: pooled(a, 'hot_loop_full', g) for a in ('k4_2', 'elreyleon', arm)}
                        for w in WEATHERS for g in [[x for x in rows if x['weather'] == w]] if g})
        if len(rows) == len(cases):
            out['leave_one_building_out_pct'] = {
                b: pooled(arm, 'hot_loop_full', [x for x in rows if x['building'] != b])
                for b in sorted({x['building'] for x in rows})}
            out['passed'] = (out['pooled_vs_hot_loop_pct'] <= CRITERIA['pooled_change_pct_max']
                             and out['worst']['change_pct'] <= CRITERIA['case_change_pct_max'])
    worker.write(OUT / 'review.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'cases'}, indent=1, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', choices=('lock', 'generate', 'run', 'review'))
    parser.add_argument('--task', nargs=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.task:
        run_task(args.task[0], int(args.task[1]))
    elif args.command == 'lock':
        print(lock())
    elif args.command == 'generate':
        generate()
    elif args.command == 'run':
        run(args.workers)
    elif args.command == 'review':
        review()


if __name__ == '__main__':
    main()

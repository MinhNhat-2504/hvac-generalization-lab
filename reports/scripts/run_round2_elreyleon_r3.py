"""R3 (deferred release without load test) on the 39 dev cases, then a fresh P7 cohort. Locked 2026-12-09 before any
R3 rollout.

Stage dev  : arm g_m1_r3 on the 39 exposed cases of elreyleon_guards_20261208 (same lean loop); compared with the
             locked g_m1_r2 and unchanged elreyleon results there. Descriptive; does not gate P7.
Stage P7   : six new buildings (first six valid seeds from 2026120930) x phoenix_6 (Aug-Sep hot-dry), singapore_3
             (tropical, Mar-Apr), minneapolis_1 (Jan, cold); none used before with this controller. Arms hot_loop_full,
             elreyleon (unchanged), g_m1_r2 (Kaggle v1 guard), g_m1_r3.
Criteria   : g_m1_r3 passes if pooled <= -1% vs hot_loop_full and every case <= +3%. Kaggle choice between r2 and
             r3: r3 if it passes AND its pooled loss is lower than r2's on P7; otherwise keep r2.

Commands: lock | run [--workers N] | --task STAGE ARM INDEX | review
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
import elreyleon_guards_r3 as r3
import k4_needed_early_soon as k4_early_soon
import run_round2_elreyleon_guards as dev
import run_round2_elreyleon_p6 as p6

worker, benchmark, rescan = dev.worker, dev.benchmark, dev.rescan
OUT = dev.ROOT / 'elreyleon_r3_20261209'
SCENARIOS = Path('smart_buildings/holdout_elreyleon_p7_20261209')
SEED_START, SEED_ATTEMPTS, BUILDING_COUNT = 2026120930, 30, 6
WEATHERS = ('phoenix_6', 'singapore_3', 'minneapolis_1')
P7_ARMS = ('hot_loop_full', 'elreyleon', 'g_m1_r2', 'g_m1_r3')
SCRIPT = Path(__file__).resolve()


def protocol():
    p6proto = worker.read(p6.OUT / 'protocol.json')
    sources = (SCRIPT, Path(r3.__file__), Path(guards.__file__), Path(dev.__file__), Path(p6.__file__),
               p6.GENERATOR)
    weather = [worker.ROOT / 'smart_buildings/weather' / (w + '.yaml') for w in WEATHERS]
    return dict(elreyleon=p6proto['elreyleon'], hot_loop_full=p6proto['hot_loop_full'],
                dev_plan_sha256=worker.sha(dev.OUT / 'plan.json'),
                sources={p.relative_to(worker.REPO).as_posix(): worker.sha(p) for p in sources},
                weather_inputs={p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in weather},
                seed_start=SEED_START, seed_attempts=SEED_ATTEMPTS, buildings=BUILDING_COUNT, weather=list(WEATHERS),
                scenarios=SCENARIOS.as_posix(), p7_arms=list(P7_ARMS), steps=8640, reset_seed=20261202,
                criteria='g_m1_r3: pooled <= -1% vs hot_loop_full and every case <= +3%',
                kaggle_choice='r3 if it passes and its P7 pooled loss < r2 P7 pooled loss; else keep r2',
                designed_from='r2_decisions_20261209 diagnostic on 8 exposed dev cases; no R3 rollout before lock')


def lock():
    path = OUT / 'protocol.json'
    expected = protocol()
    if path.exists():
        existing = worker.read(path)
        existing.pop('locked_at')
        assert existing == expected, 'protocol changed'
    else:
        for root in {worker.REPO, worker.ROOT}:
            assert not (root / SCENARIOS).exists()
            stems = {p.stem for p in (root / 'smart_buildings').rglob('building_2026120[93]*')}
            reserved = {f'building_{s}' for s in range(SEED_START, SEED_START + SEED_ATTEMPTS)}
            assert not stems.intersection(reserved), 'seed already materialized'
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, dict(expected, locked_at=datetime.now(timezone.utc).isoformat()))
    return worker.sha(path)


def generate():
    h = lock()
    receipt = OUT / 'cohort.json'
    if receipt.exists():
        return verify(h)
    target = worker.ROOT / SCENARIOS
    started = OUT / 'generation_started.json'
    assert not started.exists() and not target.exists()
    worker.write(started, dict(protocol_sha256=h))
    cwd = Path.cwd()
    try:
        os.chdir(worker.ROOT)
        sys.path.insert(0, str(worker.ROOT))
        helper = worker.load('p7_holdout', p6.GENERATOR)
        buildings = helper.build_valid_set(SEED_START, BUILDING_COUNT, list(WEATHERS), SCENARIOS,
                                           max_attempts=SEED_ATTEMPTS)
    finally:
        os.chdir(cwd)
    assert len(buildings) == BUILDING_COUNT
    cases = [dict(building=b, weather=w, scenarios=SCENARIOS.as_posix()) for b in buildings for w in WEATHERS]
    paths = [p for p in target.rglob('*') if p.is_file()]
    paths.extend(worker.ROOT / 'smart_buildings/buildings' / (b + '.yaml') for b in buildings)
    files = {p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in sorted(paths)}
    worker.write(receipt, dict(protocol_sha256=h, buildings=buildings, cases=cases, files=files))
    print('P7_COHORT_LOCKED', *buildings, flush=True)
    return cases


def verify(h):
    c = worker.read(OUT / 'cohort.json')
    assert c['protocol_sha256'] == h
    for name, digest in c['files'].items():
        assert worker.sha(worker.ROOT / name) == digest, name
    return c['cases']


def policy_class(arm, proto):
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    if arm == 'hot_loop_full':
        path = worker.REPO / proto['hot_loop_full']['path']
        assert worker.sha(path) == proto['hot_loop_full']['sha256']
        return benchmark.load_notebook_policy(path)
    path = worker.REPO / proto['elreyleon']['path']
    assert worker.sha(path) == proto['elreyleon']['sha256']
    cls = rescan.load_policy(path)
    return {'elreyleon': lambda: cls, 'g_m1_r2': lambda: guards.make(cls, ('M1', 'R2')),
            'g_m1_r3': lambda: r3.make(cls)}[arm]()


def episode(cls, case):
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
    for _ in range(8640):
        obs, reward, done, truncated, _ = env.step(ev.validate_action(policy.get_action(obs), spec))
        assert not done and not truncated
        _, resp = env.get_reward_info_and_response()
        sums['loss'] -= float(reward)
        sums['comfort'] -= .6 * float(resp.normalized_productivity_regret)
        sums['energy_carbon'] += .2 * float(resp.normalized_energy_cost + resp.normalized_carbon_emission)
    stats = dict(getattr(policy, 'stats', {}))
    assert int(stats.get('guarded_steps', 0)) == 0 and int(getattr(policy, 'controller_errors', 0)) == 0
    return dict(means={k: v / 8640 for k, v in sums.items()}, guard_stats=dict(getattr(policy, 'guard_stats', {})))


def items(cases7):
    out = [('dev', 'g_m1_r3', i) for i in range(39)]
    out += [('p7', a, i) for i in range(len(cases7)) for a in P7_ARMS]
    return out


def target(stage, arm, index, cases7):
    c = worker.read(dev.OUT / 'plan.json')['cases'][index] if stage == 'dev' else cases7[index]
    return c, OUT / stage / arm / f"{c['building']}__{c['weather']}.json"


def run_task(stage, arm, index):
    proto = worker.read(OUT / 'protocol.json')
    cases7 = verify(worker.sha(OUT / 'protocol.json'))
    case, out = target(stage, arm, index, cases7)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    res = episode(policy_class(arm, proto), case)
    worker.write(out, dict(status='complete_verified', stage=stage, arm=arm, case=case, **res,
                           protocol_sha256=worker.sha(OUT / 'protocol.json')))


def run(workers):
    cases7 = generate()
    todo = items(cases7)
    active, done = [], set()
    while len(done) < len(todo):
        for it in active[:]:
            code = it['p'].poll()
            if code is None:
                continue
            it['log'].close()
            active.remove(it)
            if code:
                for x in active:
                    x['p'].wait()
                raise RuntimeError(f"task failed {todo[it['i']]}")
            done.add(it['i'])
        for i, (stage, arm, index) in enumerate(todo):
            if i in done or any(x['i'] == i for x in active):
                continue
            if target(stage, arm, index, cases7)[1].exists():
                done.add(i)
                continue
            if len(active) >= workers:
                break
            (OUT / 'logs').mkdir(parents=True, exist_ok=True)
            log = (OUT / 'logs' / f'{stage}__{arm}__{index}.log').open('a')
            p = subprocess.Popen(['unshare', '-rn', sys.executable, '-u', str(SCRIPT), '--task', stage, arm,
                                  str(index)], stdout=log, stderr=subprocess.STDOUT)
            active.append(dict(i=i, p=p, log=log))
        worker.write(OUT / 'status.json', dict(status='running', completed=len(done), total=len(todo),
                                               updated_at=time.time()))
        if len(done) < len(todo):
            time.sleep(10)
    worker.write(OUT / 'status.json', dict(status='complete_verified', completed=len(done), total=len(todo)))
    review()


def review():
    cases7 = verify(worker.sha(OUT / 'protocol.json'))
    devrev = worker.read(dev.OUT / 'review.json')
    r2rows = {(c['building'], c['weather']): c for c in devrev['arms']['g_m1_r2']['cases']}
    rows = []
    for i in range(39):
        case, f = target('dev', 'g_m1_r3', i, cases7)
        if f.exists():
            b = r2rows[(case['building'], case['weather'])]
            loss = worker.read(f)['means']['loss']
            rows.append(dict(building=case['building'], weather=case['weather'], r3=loss, r2=b['loss'],
                             elreyleon=b['elreyleon'], hot_loop=b['hot_loop'],
                             r3_vs_hot_loop_pct=100 * (loss / b['hot_loop'] - 1)))
    pct = lambda a, b, g: 100 * (sum(x[a] for x in g) / sum(x[b] for x in g) - 1)
    out = dict(dev=dict(completed=len(rows)))
    if rows:
        out['dev'].update(r3_vs_hot_loop=pct('r3', 'hot_loop', rows), r2_vs_hot_loop=pct('r2', 'hot_loop', rows),
                          r3_vs_elreyleon=pct('r3', 'elreyleon', rows), r3_vs_r2=pct('r3', 'r2', rows),
                          worst=max(rows, key=lambda x: x['r3_vs_hot_loop_pct']),
                          cases_above_3pct=sum(x['r3_vs_hot_loop_pct'] > 3 for x in rows))
    p7 = []
    for i, c in enumerate(cases7):
        got = {}
        for a in P7_ARMS:
            f = target('p7', a, i, cases7)[1]
            if f.exists():
                got[a] = worker.read(f)['means']['loss']
        if len(got) == len(P7_ARMS):
            p7.append(dict(building=c['building'], weather=c['weather'], **got,
                           **{f'{a}_pct': 100 * (got[a] / got['hot_loop_full'] - 1) for a in P7_ARMS[1:]}))
    out['p7'] = dict(completed=len(p7), total=len(cases7), cases=p7)
    if p7:
        out['p7'].update({f'{a}_pooled_pct': pct(a, 'hot_loop_full', p7) for a in P7_ARMS[1:]})
        out['p7'].update({f'{a}_worst_pct': max(x[f'{a}_pct'] for x in p7) for a in P7_ARMS[1:]})
        if len(p7) == len(cases7):
            passed = out['p7']['g_m1_r3_pooled_pct'] <= -1 and out['p7']['g_m1_r3_worst_pct'] <= 3
            out['p7']['r3_passed'] = passed
            out['p7']['kaggle_choice'] = 'g_m1_r3' if passed and pct('g_m1_r3', 'g_m1_r2', p7) < 0 else 'g_m1_r2'
            out['p7']['r3_vs_r2_pct'] = pct('g_m1_r3', 'g_m1_r2', p7)
            out['p7']['r3_vs_elreyleon_pct'] = pct('g_m1_r3', 'elreyleon', p7)
            out['p7']['r2_vs_elreyleon_pct'] = pct('g_m1_r2', 'elreyleon', p7)
    worker.write(OUT / 'review.json', out)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != 'cases'}) for k, v in out.items()}, indent=1,
                     default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', nargs='?', choices=('lock', 'generate', 'run', 'review'))
    ap.add_argument('--task', nargs=3)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    if a.task:
        run_task(a.task[0], a.task[1], int(a.task[2]))
    elif a.command == 'lock':
        print(lock())
    elif a.command == 'generate':
        generate()
    elif a.command == 'run':
        run(a.workers)
    elif a.command == 'review':
        review()


if __name__ == '__main__':
    main()

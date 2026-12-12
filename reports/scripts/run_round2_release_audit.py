"""Zone-release safety audit of the unchanged public elreyleon controller.

Replays every completed elreyleon episode (10 exposed gate cases, 27 new-building transfer cases, 12 P5 cases)
with trace parity against its frozen receipt, and logs, for every occupied-hour zone step, whether the controller
had released (relaxed) the zone and how many people the simulator actually had in it. Read-only: the controller is
not changed; the audit only observes `policy.released`, the targets in `policy.debug` and simulator zone infos.

Commands: lock | run [--workers N] | --task CASE_JSON | review
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import run_round2_elreyleon_transfer as transfer

worker, benchmark = transfer.worker, transfer.benchmark
ROOT = worker.REPO / 'experiments/round2'
OUT = ROOT / 'release_audit_20261208'
SOURCES = {'gate': ROOT / 'public_rescan_20261208/elreyleon/jobs',
           'transfer27': ROOT / 'elreyleon_transfer_20261208/elreyleon/jobs',
           'p5': ROOT / 'elreyleon_p5_20261208/elreyleon/jobs'}
SCRIPT = Path(__file__).resolve()


def lock():
    model = worker.read(transfer.OUT / 'plan.json')['models'][transfer.ARM]
    cases = []
    for cohort, folder in SOURCES.items():
        for receipt_path in sorted(folder.glob('bench__*.json')):
            receipt = worker.read(receipt_path)
            assert receipt['status'] == 'complete_verified' and receipt['steps'] == 8640
            assert worker.sha(receipt_path.with_suffix('.csv')) == receipt['trace_sha256']
            cases.append(dict(cohort=cohort, task=receipt['task'],
                              trace=receipt_path.with_suffix('.csv').relative_to(worker.REPO).as_posix(),
                              trace_sha256=receipt['trace_sha256']))
    assert len(cases) == 49, len(cases)
    plan = dict(model=model, cases=cases,
                sources={p.name: worker.sha(p) for p in (SCRIPT, Path(transfer.__file__))},
                definitions=dict(
                    released_step='controller has the zone in policy.released AND its comfort target is wider than the band',
                    false_release='released_step with simulator zone average_occupancy > 0',
                    scope='all steps with comfort_mode_now (occupied schedule); parity with frozen trace required'),
                rule='Observation only. No controller change, no threshold, no tuning. All 49 episodes reported.')
    path = OUT / 'plan.json'
    if path.exists():
        assert worker.read(path) == plan, 'locked plan changed'
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, plan)
    return plan


def key(case):
    t = case['task']
    return f"{case['cohort']}__{t['building']}__{t['weather']}"


def run_task(index):
    plan = worker.read(OUT / 'plan.json')
    case = plan['cases'][index]
    out = OUT / 'cases' / key(case)
    if (out / 'summary.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    notebook = worker.REPO / plan['model']['path']
    assert worker.sha(notebook) == plan['model']['sha256']
    trace = worker.REPO / case['trace']
    assert worker.sha(trace) == case['trace_sha256']
    with trace.open(newline='') as handle:
        reference = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    cls = transfer.rescan.load_policy(notebook)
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
    task = case['task']
    folder = worker.ROOT / task['scenarios'] / task['building'] / task['weather']
    env = ev.load_hybrid_environment(folder / 'config.gin')
    spec = env.action_spec()
    policy = cls(ev.create_building_meta_data(env, folder), spec)
    zone_of = {device: z.zone_id for z in env.building.zones for device in z.devices}
    obs, _ = env.reset()
    max_diff = 0.0
    rows, events, open_events = [], [], {}
    totals = dict(occupied_zone_steps=0, released_steps=0, false_release_steps=0,
                  false_release_people_steps=0.0, false_release_comfort_k=0.0, max_false_gap_k=0.0)
    for i in range(8640):
        action = policy.get_action(obs)
        valid = ev.validate_action(action, spec)
        debug = getattr(policy, 'debug', None)
        now = bool(obs[policy.now_col] > .5)
        obs, reward, done, truncated, _ = env.step(valid)
        info, resp = env.get_reward_info_and_response()
        r = reference[i]
        assert r['epoch'] == info.start_timestamp.seconds + info.start_timestamp.nanos / 1e9
        diff = abs(float(reward) - r['reward'])
        max_diff = max(max_diff, diff)
        assert diff <= 1e-9 + 1e-6 * abs(r['reward']), (i, diff)
        if not now or debug is None:
            for j in list(open_events):
                events.append(open_events.pop(j))
            continue
        _, low, high, _ = debug
        for j, zone in enumerate(policy.zones):
            z = info.zone_reward_infos[zone_of[zone]]
            people = float(z.average_occupancy)
            totals['occupied_zone_steps'] += people > 0
            released = bool(policy.released[j]) and (low[j] < policy.comfort[0] or high[j] > policy.comfort[1])
            if not released:
                if j in open_events:
                    events.append(open_events.pop(j))
                continue
            totals['released_steps'] += 1
            if people > 0:
                gap = max(0.0, z.zone_air_temperature - z.cooling_setpoint_temperature,
                          z.heating_setpoint_temperature - z.zone_air_temperature)
                totals['false_release_steps'] += 1
                totals['false_release_people_steps'] += people
                totals['false_release_comfort_k'] += gap * people
                totals['max_false_gap_k'] = max(totals['max_false_gap_k'], gap)
                e = open_events.setdefault(j, dict(
                    zone=zone, start_step=i, hour=int(r['hour']), steps=0, max_gap_k=0.0, people=people,
                    area_m2=float(policy.area[j]), ahu_size=int(len(policy.members[policy.zone_ahu[j]])),
                    capacity=int(policy._capacity()), departures=int(policy.departures[j]), n_zones=policy.nz))
                e['steps'] += 1
                e['max_gap_k'] = max(e['max_gap_k'], gap)
            elif j in open_events:
                events.append(open_events.pop(j))
    events.extend(open_events.values())
    summary = dict(status='complete_verified', case=case, max_abs_reward_diff=max_diff, totals=totals,
                   false_release_rate=totals['false_release_steps'] / max(1, totals['released_steps']),
                   events=events, n_zones=policy.nz,
                   occupancy_stats={k: (float(v) if not isinstance(v, (int, float)) else v)
                                    for k, v in policy.stats.items()})
    worker.write(out / 'summary.json', summary)
    print('RELEASE_AUDIT_DONE', key(case), totals, flush=True)


def run(workers):
    plan = lock()
    pending = [i for i, c in enumerate(plan['cases']) if not (OUT / 'cases' / key(c) / 'summary.json').exists()]
    active = []
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    while pending or active:
        for p, i, log in active[:]:
            code = p.poll()
            if code is None:
                continue
            log.close()
            active.remove((p, i, log))
            if code:
                raise RuntimeError(f'audit task {i} failed ({code})')
        while pending and len(active) < workers:
            i = pending.pop(0)
            log = (OUT / 'logs' / f'{key(plan["cases"][i])}.log').open('a')
            p = subprocess.Popen(['unshare', '-rn', sys.executable, '-u', str(SCRIPT), '--task', str(i)],
                                 stdout=log, stderr=subprocess.STDOUT)
            active.append((p, i, log))
        done = sum((OUT / 'cases' / key(c) / 'summary.json').exists() for c in plan['cases'])
        worker.write(OUT / 'status.json', dict(status='running', completed=done, total=len(plan['cases']),
                                               updated_at=time.time()))
        time.sleep(10)
    worker.write(OUT / 'status.json', dict(status='complete_verified', completed=len(plan['cases']),
                                           total=len(plan['cases']), updated_at=time.time()))
    review()


def review():
    plan = worker.read(OUT / 'plan.json')
    rows = []
    for case in plan['cases']:
        f = OUT / 'cases' / key(case) / 'summary.json'
        if f.exists():
            rows.append(worker.read(f))
    agg = {}
    for group in ['all'] + sorted(SOURCES):
        g = [r for r in rows if group == 'all' or r['case']['cohort'] == group]
        if not g:
            continue
        t = {k: sum(r['totals'][k] for r in g) for k in g[0]['totals'] if k != 'max_false_gap_k'}
        agg[group] = dict(episodes=len(g), **t,
                          false_release_rate=t['false_release_steps'] / max(1, t['released_steps']),
                          episodes_with_false_release=sum(r['totals']['false_release_steps'] > 0 for r in g),
                          events=sum(len(r['events']) for r in g),
                          max_false_gap_k=max(r['totals']['max_false_gap_k'] for r in g))
    events = [dict(e, building=r['case']['task']['building'], weather=r['case']['task']['weather'],
                   cohort=r['case']['cohort']) for r in rows for e in r['events']]
    worker.write(OUT / 'review.json', dict(completed=len(rows), total=len(plan['cases']), aggregate=agg,
                                           events=sorted(events, key=lambda e: -e['steps'])))
    print(json.dumps(agg, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', choices=('lock', 'run', 'review'))
    parser.add_argument('--task', type=int)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.task is not None:
        run_task(args.task)
    elif args.command == 'lock':
        lock()
    elif args.command == 'review':
        review()
    else:
        run(args.workers)


if __name__ == '__main__':
    main()

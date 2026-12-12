"""Two measurement arms for the release-audit paper (no selection, no tuning; plan locked before rollouts).

elrey_off : unchanged public elreyleon notebook with OCC_ENABLED=False (zone release off), everything else unchanged.
            Measures what zone release is worth on training buildings (gate 10), exposed new buildings (transfer 27,
            P5 12) and fresh ones (P6 18).
vn        : unchanged public vietnguyen1004 notebook (learned gate: boosted-tree P(vacant), release only at
            P >= 0.93 heating / 0.987 cooling). Second subject of the release audit on gate/transfer/P5 (49 cases):
            every released zone-step is labelled with simulator zone occupancy. Gate cases must reproduce the frozen
            rescan trace reward-for-reward.

Released step for vn: comfort-now, not holiday, tracker flag set and gate P(vacant) >= heat_p (the weaker bar), read
after the action. Commands: lock | run [--workers N] | --task ARM INDEX | review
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

import run_round2_elreyleon_guards as dev
import run_round2_elreyleon_p6 as p6

worker, rescan, benchmark = dev.worker, dev.rescan, dev.benchmark
ROOT = dev.ROOT
OUT = ROOT / 'release_ablation_20261209'
SCRIPT = Path(__file__).resolve()


def cases():
    out = [dict(c, cohort='gate') for c in worker.read(rescan.OUT / 'plan.json')['cases']]
    out += [dict(c) for c in worker.read(dev.OUT / 'plan.json')['cases']]
    out += [dict(c, cohort='p6') for c in worker.read(p6.OUT / 'cohort.json')['cases']]
    return out


def key(c):
    return f"{c['cohort']}__{c['building']}__{c['weather']}"


def lock():
    rp = worker.read(rescan.OUT / 'plan.json')['models']
    cs = cases()
    assert len(cs) == 67
    tasks = [['elrey_off', i] for i in range(67)] + [['vn', i] for i, c in enumerate(cs) if c['cohort'] != 'p6']
    plan = dict(models=dict(elreyleon=rp['elreyleon'], vietnguyen1004=rp['vietnguyen1004']), cases=cs, tasks=tasks,
                sources={p.name: worker.sha(p) for p in (SCRIPT, Path(dev.__file__), Path(p6.__file__),
                                                        Path(rescan.__file__))},
                p6_cohort_sha256=worker.sha(p6.OUT / 'cohort.json'),
                rule='Measurement only. No arm is selected or tuned from these results.')
    path = OUT / 'plan.json'
    if path.exists():
        assert worker.read(path) == plan, 'plan changed'
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, plan)
    return plan


def run_task(arm, index, steps=8640):
    plan = worker.read(OUT / 'plan.json')
    case = plan['cases'][index]
    out = OUT / arm / (key(case) + ('.json' if steps == 8640 else f'.smoke{steps}.json'))
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    model = plan['models']['elreyleon' if arm == 'elrey_off' else 'vietnguyen1004']
    path = worker.REPO / model['path']
    assert worker.sha(path) == model['sha256']
    cls = rescan.load_policy(path)
    if arm == 'elrey_off':
        cls = type('ReleaseOff', (cls,), {'OCC_ENABLED': False})
    reference = None
    if arm == 'vn' and case['cohort'] == 'gate':
        trace = rescan.OUT / 'vietnguyen1004/jobs' / (worker.key(dict(case, group='bench', arm='nb', steps=8640)) + '.csv')
        with trace.open(newline='') as h:
            reference = [float(r['reward']) for r in csv.DictReader(h)]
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
    zone_of = {device: z.zone_id for z in env.building.zones for device in z.devices}
    inner = getattr(policy, 'inner', None)
    obs, _ = env.reset()
    sums = dict(loss=0.0, comfort=0.0, energy_carbon=0.0)
    totals = dict(occupied_zone_steps=0, released_steps=0, false_release_steps=0, false_release_comfort_k=0.0,
                  max_false_gap_k=0.0, cool_released_steps=0)
    events, open_events, max_diff = [], {}, 0.0
    for i in range(steps):
        action = policy.get_action(obs)
        mask = None
        if arm == 'vn':
            flags = inner.tracker.empty
            p = np.where(flags, inner.gate_p, 0.0)
            live = inner.now and not inner.hol['holiday']
            mask = (p >= inner.heat_p) & live
            cool = (p >= inner.cool_p) & live
        obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
        assert not done and not truncated
        info, resp = env.get_reward_info_and_response()
        if reference is not None:
            d = abs(float(reward) - reference[i])
            max_diff = max(max_diff, d)
            assert d <= 1e-9 + 1e-6 * abs(reference[i]), (i, d)
        sums['loss'] -= float(reward)
        sums['comfort'] -= .6 * float(resp.normalized_productivity_regret)
        sums['energy_carbon'] += .2 * float(resp.normalized_energy_cost + resp.normalized_carbon_emission)
        if mask is None:
            continue
        if not inner.now:
            for j in list(open_events):
                events.append(open_events.pop(j))
            continue
        for j, zone in enumerate(inner.zone_ids):
            z = info.zone_reward_infos[zone_of[zone]]
            people = float(z.average_occupancy)
            totals['occupied_zone_steps'] += people > 0
            if not mask[j]:
                if j in open_events:
                    events.append(open_events.pop(j))
                continue
            totals['released_steps'] += 1
            totals['cool_released_steps'] += int(cool[j])
            if people > 0:
                gap = max(0.0, z.zone_air_temperature - z.cooling_setpoint_temperature,
                          z.heating_setpoint_temperature - z.zone_air_temperature)
                totals['false_release_steps'] += 1
                totals['false_release_comfort_k'] += gap * people
                totals['max_false_gap_k'] = max(totals['max_false_gap_k'], gap)
                e = open_events.setdefault(j, dict(zone=zone, start_step=i, hour=float(inner.gate_hour), steps=0, max_gap_k=0.0, people=people,
                                                   capacity=float(inner.tracker.cap[j]), p_vacant=float(inner.gate_p[j])))
                e['steps'] += 1
                e['max_gap_k'] = max(e['max_gap_k'], gap)
            elif j in open_events:
                events.append(open_events.pop(j))
    events.extend(open_events.values())
    result = dict(status='complete_verified', arm=arm, case=case, means={k: v / steps for k, v in sums.items()},
                  parity_max_abs_diff=max_diff if reference is not None else None,
                  audit=totals if arm == 'vn' else None, events=events, plan_sha256=worker.sha(OUT / 'plan.json'))
    worker.write(out, result)


def run(workers):
    plan = lock()
    items = [tuple(t) for t in plan['tasks']]
    active, done = [], set()
    while len(done) < len(items):
        for it in active[:]:
            code = it['p'].poll()
            if code is None:
                continue
            it['log'].close()
            active.remove(it)
            if code:
                for x in active:
                    x['p'].wait()
                raise RuntimeError(f"task failed {items[it['i']]}")
            done.add(it['i'])
        for i, (arm, index) in enumerate(items):
            if i in done or any(x['i'] == i for x in active):
                continue
            if (OUT / arm / (key(plan['cases'][index]) + '.json')).exists():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', nargs='?', choices=('lock', 'run'))
    ap.add_argument('--task', nargs=2)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--steps', type=int, default=8640)
    a = ap.parse_args()
    if a.task:
        run_task(a.task[0], int(a.task[1]), a.steps)
    elif a.command == 'lock':
        lock()
    elif a.command == 'run':
        run(a.workers)


if __name__ == '__main__':
    main()

"""Isolated, version-locked V10/V12 measurements. Copy beside manifest.json.

No imports from hvaclab or the Round One checkout are permitted. Each episode
runs in a fresh subprocess; resumption reuses only fully verified episodes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def check(root):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError('Source/input changed: ' + name)
    return manifest


def job_key(task):
    return f"{task['building']}__{task['weather']}__{task['policy']}"


def verify_result(root, stage, task):
    folder = root / 'results' / stage
    path = folder / (job_key(task) + '.json')
    value = json.loads(path.read_text(encoding='utf-8'))
    if (value['status'] != 'complete_verified' or value['task'] != task
            or value['manifest_sha256'] != digest(root / 'manifest.json')):
        raise ValueError('Result identity mismatch')
    trace = folder / (job_key(task) + '.csv')
    if digest(trace) != value['trace_sha256']:
        raise ValueError('Trace changed')
    with trace.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != task['steps'] or not rows:
        raise ValueError('Incomplete trace')
    rewards = [float(row['reward']) for row in rows]
    for i, row in enumerate(rows):
        numbers = [float(row[k]) for k in ('epoch', 'reward', 'comfort', 'energy', 'carbon', 'occupancy')]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError('Nonfinite measurement')
        if not math.isclose(-numbers[1], sum(numbers[2:5]), rel_tol=1e-5, abs_tol=1e-10):
            raise ValueError('Reward decomposition changed')
        if i and numbers[0] != float(rows[i-1]['epoch']) + 300:
            raise ValueError('Clock changed')
    expected = abs(sum(rewards) / len(rows))
    if not math.isclose(expected, value['loss'], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('Loss does not match trace')
    return value


def worker(root, stage, task):
    check(root)
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import numpy as np
    from numba import njit
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import boiler, simulator_flexible_floor_plan
    for module in (ev, boiler, simulator_flexible_floor_plan):
        if not Path(module.__file__).resolve().is_relative_to(root / 'smart_buildings'):
            raise RuntimeError('Simulator import escaped isolated checkout')
    random.seed(task['seed'])
    np.random.seed(task['seed'])

    @njit
    def seed_numba(seed):
        np.random.seed(seed)

    seed_numba(task['seed'])
    policy_path = root / 'policies' / (task['policy'] + '.py')
    module_spec = importlib.util.spec_from_file_location('frozen_policy', policy_path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    folder = root / 'smart_buildings/training_scenarios' / task['building'] / task['weather']
    env = ev.load_hybrid_environment(folder / 'config.gin')
    meta = ev.create_building_meta_data(env, folder)
    spec = env.action_spec()
    policy = module.FinalPolicy(meta, spec)
    obs, _ = env.reset()
    trace = root / 'results' / stage / (job_key(task) + '.csv')
    trace.parent.mkdir(parents=True, exist_ok=True)
    temporary = trace.with_suffix('.csv.tmp')
    total = 0.0
    started = time.monotonic()
    control_seconds = 0.0
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('epoch', 'reward', 'comfort', 'energy', 'carbon', 'occupancy'))
        for i in range(task['steps']):
            tick = time.perf_counter()
            action = ev.validate_action(policy.get_action(obs), spec)
            for key in ('continuous_action', 'discrete_action'):
                values = action[key]
                bound = spec[key]
                if (not np.isfinite(values).all() or np.any(values < bound.low)
                        or np.any(values > bound.high)):
                    raise ValueError('Action outside declared bounds: ' + key)
            control_seconds += time.perf_counter() - tick
            obs, reward, ended, truncated, _ = env.step(action)
            info, response = env.get_reward_info_and_response()
            if float(reward) != float(response.agent_reward_value):
                raise ValueError('Rejected action or scorer mismatch')
            epoch = info.start_timestamp.seconds + info.start_timestamp.nanos / 1e9
            writer.writerow((epoch, float(reward),
                             -.6 * float(response.normalized_productivity_regret),
                             .2 * float(response.normalized_energy_cost),
                             .2 * float(response.normalized_carbon_emission),
                             float(response.total_occupancy)))
            total += float(reward)
            if (ended or truncated) and i + 1 < task['steps']:
                raise ValueError('Episode ended early')
            if (i+1) % 288 == 0:
                print(f'HEARTBEAT {i+1}/{task["steps"]}', flush=True)
    temporary.replace(trace)
    value = dict(status='complete_verified', task=task,
                 manifest_sha256=digest(root / 'manifest.json'), trace_sha256=digest(trace),
                 loss=abs(total/task['steps']), seconds=time.monotonic()-started,
                 controller_seconds=control_seconds, timezone=meta['time_zone'],
                 simulator_file=str(Path(ev.__file__).resolve()))
    write(trace.with_suffix('.json'), value)
    verify_result(root, stage, task)


def schedule(root, stage):
    manifest = check(root)
    tasks = manifest['stages'][stage]
    folder = root / 'results' / stage
    folder.mkdir(parents=True, exist_ok=True)
    # The exclusive lock is removed on normal/exceptional Python exit. After a
    # host crash, inspect the PID before manually removing a stale lock.
    lock = folder / 'coordinator.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    try:
        for i, task in enumerate(tasks):
            if not (folder / (job_key(task)+'.json')).exists():
                write(folder/'status.json', dict(status='running', completed=i,
                      total=len(tasks), task=task, updated_at=time.time()))
                with (folder/(job_key(task)+'.log')).open('a', encoding='utf-8') as log:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                    'worker', '--root', str(root), '--stage', stage,
                                    '--index', str(i)], cwd=root, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
            verify_result(root, stage, task)
            print(f'COMPLETE {i+1}/{len(tasks)} {job_key(task)}', flush=True)
        results = [verify_result(root, stage, t) for t in tasks]
        means = {p: sum(r['loss'] for r in results if r['task']['policy']==p)
                 / sum(r['task']['policy']==p for r in results) for p in ('V10', 'V12')}
        write(folder/'summary.json', dict(status='complete_verified', means=means,
              scope='Integration only' if stage=='smoke' else 'Exposed training evaluation; not hidden Kaggle score or independent paper evidence',
              manifest_sha256=digest(root/'manifest.json')))
        write(folder/'status.json', dict(status='complete_verified', completed=len(tasks),
              total=len(tasks), updated_at=time.time()))
    except Exception as error:
        write(folder/'status.json', dict(status='failed', error=repr(error), updated_at=time.time()))
        raise
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run', 'worker'))
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--stage', choices=('smoke', 'pilot', 'training'), default='smoke')
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = check(root)
    if args.command == 'check':
        print('ROUND2_INPUTS_VERIFIED', manifest['upstream_commit'], len(manifest['files']))
    elif args.command == 'worker':
        worker(root, args.stage, manifest['stages'][args.stage][args.index])
    else:
        if args.stage != 'smoke':
            for task in manifest['stages']['smoke']:
                verify_result(root, 'smoke', task)
        schedule(root, args.stage)


if __name__ == '__main__':
    main()

"""Parity check: the packaged Kaggle notebook (elreyleon + M1 + R2) must reproduce the P6 g_m1_r2 result exactly.

Executes every code cell except the Kaggle data-path cell and the server .run() call, takes
GuardedSubmissionPolicy, replays P6 case 0 for 8640 steps with the same lean loop and seeds, and compares the mean
loss with elreyleon_p6_20261208/g_m1_r2/<case>.json. Writes kaggle_push/package_parity.json.
"""
import json
import os
import random
import sys
import types

import numpy as np

import run_round2_elreyleon_p6 as p6

worker, benchmark = p6.worker, p6.benchmark
PUSH = p6.OUT / 'kaggle_push'


def main():
    nb_path = PUSH / 'submission.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    benchmark.STUB = p6.OUT / 'stub'
    benchmark.ensure_stub()
    sys.path.insert(0, str(benchmark.STUB))
    module = types.ModuleType('packaged_policy')
    sys.modules[module.__name__] = module
    scope = vars(module)
    scope['DATA_ROOT'] = worker.ROOT
    for i, cell in enumerate(c for c in nb['cells'] if c['cell_type'] == 'code'):
        source = ''.join(cell['source'])
        if i == 0:
            assert 'DATA_ROOT' in source and '/kaggle/input' in source
            continue
        if 'SmartBuildingsInferenceServer(' in source:
            source = source.split('smart_buildings_inference_server.SmartBuildingsInferenceServer(')[0]
        exec(compile(source, f'submission.ipynb:{i}', 'exec'), scope)
    cls = scope['GuardedSubmissionPolicy']
    assert cls.GUARD_PARTS == ('M1', 'R2')
    cases = p6.verify_cohort(worker.sha(p6.OUT / 'protocol.json'))
    case = cases[0]
    frozen = worker.read(p6.OUT / 'g_m1_r2' / f"{case['building']}__{case['weather']}.json")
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
    loss = 0.0
    for _ in range(8640):
        obs, reward, done, truncated, _ = env.step(ev.validate_action(policy.get_action(obs), spec))
        loss -= float(reward)
    got = loss / 8640
    result = dict(case=case, notebook_sha256=worker.sha(nb_path), got=got, frozen=frozen['means']['loss'],
                  abs_diff=abs(got - frozen['means']['loss']), guard_stats=policy.guard_stats,
                  frozen_guard_stats=frozen['guard_stats'], controller_errors=policy.controller_errors,
                  guarded_steps=int(policy.stats.get('guarded_steps', 0)))
    result['passed'] = result['abs_diff'] == 0.0 and result['guard_stats'] == result['frozen_guard_stats']
    worker.write(PUSH / 'package_parity.json', result)
    print(json.dumps(result, indent=1, default=str))


if __name__ == '__main__':
    main()

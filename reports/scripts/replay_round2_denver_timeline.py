"""Figure data: one false release on transfer building 2026120550 / denver_7, unchanged vs guarded (M1+R2).

Replays the first six days (1,728 steps) of the case for ARM in {unchanged, guarded}; the unchanged arm must match
the frozen elreyleon trace reward-for-reward. Logs every step of zone VAV_30 (temperature, comfort setpoints,
controller target band, release flag, simulator occupancy). Output:
experiments/round2/release_audit_20261208/denver_timeline/<arm>.csv
"""
import csv
import os
import random
import sys

import numpy as np

import elreyleon_guards as guards
import run_round2_elreyleon_guards as dev

worker, rescan, benchmark = dev.worker, dev.rescan, dev.benchmark
OUT = dev.ROOT / 'release_audit_20261208/denver_timeline'
ZONE = 'VAV_30'
STEPS = 6 * 288


def main(arm):
    plan = worker.read(dev.OUT / 'plan.json')
    case = plan['cases'][18]
    assert case['building'] == 'building_2026120550' and case['weather'] == 'denver_7'
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    cls = rescan.load_policy(worker.REPO / plan['model']['path'])
    if arm == 'guarded':
        cls = guards.make(cls, ('M1', 'R2'))
    trace = dev.COHORTS['transfer27']['elreyleon'] / dev.receipt_name(case).replace('.json', '.csv')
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
    j = list(policy.zones).index(ZONE)
    obs, _ = env.reset()
    rows = []
    for i in range(STEPS):
        action = policy.get_action(obs)
        estimate, low, high, reading = policy.debug
        obs, reward, done, truncated, _ = env.step(ev.validate_action(action, spec))
        info, resp = env.get_reward_info_and_response()
        if arm == 'unchanged':
            assert abs(float(reward) - reference[i]) <= 1e-9 + 1e-6 * abs(reference[i]), i
        z = info.zone_reward_infos[zone_of[ZONE]]
        rows.append(dict(step=i, epoch=info.start_timestamp.seconds, people=float(z.average_occupancy),
                         temperature=float(z.zone_air_temperature), heating_sp=float(z.heating_setpoint_temperature),
                         cooling_sp=float(z.cooling_setpoint_temperature), target_low=float(low[j]),
                         target_high=float(high[j]), released=int(policy.released[j]),
                         building_count=float(obs[policy.count_col]) if policy.count_col is not None else np.nan,
                         step_comfort=-.6 * float(resp.normalized_productivity_regret)))
    with (OUT / f'{arm}.csv').open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('DONE', arm, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

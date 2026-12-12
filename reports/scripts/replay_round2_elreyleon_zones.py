"""Read-only, trace-parity full-episode replay of one audited elreyleon case, logging zone temperatures.

Usage: replay_round2_elreyleon_zones.py CASE_KEY   (a key of release_audit_20261208/cases, e.g.
p5__building_2026120806__atlanta_4). Writes release_audit_20261208/zone_replays/CASE_KEY/{zone_steps.csv,status.json}.
Logs every occupied-schedule step for every zone: simulator temperature, setpoints, people, controller reading,
estimate, targets, release flag, airflow, and the controller's per-zone gain. No controller change.
"""
import csv
import json
import os
import random
import sys

import numpy as np

import run_round2_release_audit as audit

worker, benchmark, transfer = audit.worker, audit.benchmark, audit.transfer


def main(case_key):
    plan = worker.read(audit.OUT / 'plan.json')
    case = next(c for c in plan['cases'] if audit.key(c) == case_key)
    out = audit.OUT / 'zone_replays' / case_key
    out.mkdir(parents=True, exist_ok=True)
    notebook = worker.REPO / plan['model']['path']
    assert worker.sha(notebook) == plan['model']['sha256']
    trace = worker.REPO / case['trace']
    assert worker.sha(trace) == case['trace_sha256']
    with trace.open(newline='') as handle:
        reference = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    benchmark.STUB = audit.OUT / 'stub'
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
    ahu_of = {}
    for a, group in enumerate(policy.members):
        for j in group:
            ahu_of[int(j)] = a
    obs, _ = env.reset()
    max_diff = 0.0
    handle = (out / 'zone_steps.csv').open('w', newline='')
    writer = None
    for i in range(8640):
        action = policy.get_action(obs)
        valid = ev.validate_action(action, spec)
        debug = getattr(policy, 'debug', None)
        now = bool(obs[policy.now_col] > .5)
        regime = getattr(policy, 'regime', '')
        lead_scale = float(getattr(policy, 'lead_scale', np.nan))
        obs, reward, done, truncated, _ = env.step(valid)
        info, resp = env.get_reward_info_and_response()
        r = reference[i]
        assert r['epoch'] == info.start_timestamp.seconds + info.start_timestamp.nanos / 1e9
        diff = abs(float(reward) - r['reward'])
        max_diff = max(max_diff, diff)
        assert diff <= 1e-9 + 1e-6 * abs(r['reward']), (i, diff)
        if not now or debug is None:
            continue
        estimate, low, high, reading = debug
        for j, zone in enumerate(policy.zones):
            z = info.zone_reward_infos[zone_of[zone]]
            row = dict(step=i, epoch=int(r['epoch']), hour=r['hour'], zone=zone, ahu=ahu_of.get(j, -1),
                       area_m2=float(policy.area[j]), people=float(z.average_occupancy),
                       temperature=float(z.zone_air_temperature),
                       heating_sp=float(z.heating_setpoint_temperature), cooling_sp=float(z.cooling_setpoint_temperature),
                       reading=float(reading[j]), estimate=float(estimate[j]),
                       target_low=float(low[j]), target_high=float(high[j]),
                       released=int(policy.released[j]), airflow=float(z.air_flow_rate),
                       gain=float(policy.gain[j]), gain0=float(policy.gain0[j]),
                       regime=regime, lead_scale=lead_scale, step_comfort=r['comfort'])
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
        if (i + 1) % 1440 == 0:
            print('ZONE_REPLAY', case_key, i + 1, '/ 8640', flush=True)
    handle.close()
    status = dict(status='complete_verified', case=case, max_abs_reward_diff=max_diff,
                  runner_sha256=worker.sha(__file__), zone_steps_sha256=worker.sha(out / 'zone_steps.csv'))
    (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(status, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

"""Read-only, trace-parity replay of the first six days of the Denver tail."""

import argparse
import csv
import json
import os
import random
import sys

import numpy as np
from numba import njit

import review_round2_elreyleon_denver as audit
import run_round2_elreyleon_transfer as transfer


@njit
def seed_numba(seed):
    np.random.seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-zone-release", action="store_true")
    args = parser.parse_args()
    worker, benchmark = transfer.worker, transfer.benchmark
    path = audit.TRANSFER / "elreyleon/jobs" / (audit.KEY + ".csv")
    receipt, reference = audit.load(path)
    expected = worker.read(transfer.OUT / "plan.json")["models"][transfer.ARM]
    notebook = worker.REPO / expected["path"]
    assert worker.sha(notebook) == expected["sha256"]
    out = transfer.OUT / ("denver_0550_no_zone_release" if args.no_zone_release else "denver_0550_replay")
    out.mkdir(exist_ok=True)
    if args.no_zone_release:
        source = transfer.OUT / "denver_0550_replay"
        assert worker.read(source / "status.json")["max_abs_reward_diff"] == 0
        protocol = dict(candidate="OCC_ENABLED=False, all other controller paths unchanged",
                        case=receipt["task"], steps=1728, reset_seed=20261202,
                        phase="Diagnostic prefix, not a performance qualification",
                        rule="Compare prefix and episode day index 5 against frozen original. No tuning.",
                        reference_trace_sha256=receipt["trace_sha256"], notebook_sha256=expected["sha256"],
                        diagnosis_sha256=worker.sha(source / "diagnostics.json"),
                        runner_sha256=worker.sha(__file__))
        lock = out / "protocol.json"
        if lock.exists():
            assert worker.read(lock) == protocol
        else:
            worker.write(lock, protocol)
    benchmark.STUB = out / "stub"
    benchmark.ensure_stub()
    cls = transfer.rescan.load_policy(notebook)
    if args.no_zone_release:
        cls = type("NoZoneReleaseDiagnostic", (cls,), {"OCC_ENABLED": False})
    os.chdir(worker.ROOT)
    sys.path.insert(0, str(worker.ROOT))
    from smart_buildings import evaluate as ev

    random.seed(20261202)
    np.random.seed(20261202)
    seed_numba(20261202)
    task = receipt["task"]
    folder = worker.ROOT / task["scenarios"] / task["building"] / task["weather"]
    env = ev.load_hybrid_environment(folder / "config.gin")
    spec = env.action_spec()
    policy = cls(ev.create_building_meta_data(env, folder), spec)
    zones_by_device = {device: z.zone_id for z in env.building.zones for device in z.devices}
    assert all(device in zones_by_device for device in policy.zones)
    obs, _ = env.reset()
    results = []
    max_diff = 0.0
    delta = {key: dict(loss=0.0, comfort=0.0, energy_carbon=0.0)
             for key in ("prefix", "day_5")}
    first_divergence = None
    for i in range(6 * 288):
        action = policy.get_action(obs)
        valid = ev.validate_action(action, spec)
        assert all(np.array_equal(action[k], valid[k]) for k in action)
        debug = getattr(policy, "debug", None)
        now = bool(obs[policy.now_col] > .5)
        obs, reward, done, truncated, _ = env.step(valid)
        assert not done and not truncated
        info, resp = env.get_reward_info_and_response()
        r = reference[i]
        assert r["epoch"] == info.start_timestamp.seconds + info.start_timestamp.nanos / 1e9
        diff = abs(float(reward) - r["reward"])
        max_diff = max(max_diff, diff)
        if not args.no_zone_release:
            assert diff <= 1e-9 + 1e-6 * abs(r["reward"]), (i, diff)
        elif first_divergence is None and diff > 1e-9:
            first_divergence = i
        comfort = -.6 * float(resp.normalized_productivity_regret)
        energy_carbon = .2 * float(resp.normalized_energy_cost + resp.normalized_carbon_emission)
        for key in ("prefix", "day_5") if i >= 5 * 288 else ("prefix",):
            delta[key]["loss"] += r["reward"] - float(reward)
            delta[key]["comfort"] += comfort - r["comfort"]
            delta[key]["energy_carbon"] += energy_carbon - r["energy"] - r["carbon"]
        assert float(resp.total_occupancy) == r["occupancy"]
        if 14 <= r["hour"] <= 18 and resp.total_occupancy > 0 and debug is not None:
            estimate, low, high, reading = debug
            for j, zone in enumerate(policy.zones):
                z = info.zone_reward_infos.get(zones_by_device[zone])
                assert z is not None, zone
                relaxed = now and (low[j] < policy.comfort[0] or high[j] > policy.comfort[1])
                results.append(dict(
                    step=i, epoch=int(r["epoch"]), hour=int(r["hour"]), zone=zone,
                    released=int(policy.released[j]), relaxed=int(relaxed),
                    people=z.average_occupancy, temperature=z.zone_air_temperature,
                    hot_gap=max(0, z.zone_air_temperature - z.cooling_setpoint_temperature),
                    cold_gap=max(0, z.heating_setpoint_temperature - z.zone_air_temperature),
                    target_low=float(low[j]), target_high=float(high[j]),
                    reading=float(reading[j]), estimated=float(estimate[j]),
                    airflow=z.air_flow_rate, comfort_loss=comfort,
                ))
        if (i + 1) % 288 == 0:
            print("DENVER_REPLAY", i + 1, "/", 6 * 288, flush=True)
    assert results
    with (out / "zone_trace.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = {"status": "complete_verified", "steps": 6 * 288, "max_abs_reward_diff": max_diff,
              "zone_rows": len(results), "guarded_steps": policy.stats.get("guarded_steps", 0),
              "controller_errors": policy.controller_errors, "source_sha256": expected["sha256"]}
    if args.no_zone_release:
        report.update(delta_vs_original=delta, first_reward_divergence=first_divergence,
                      protocol_sha256=worker.sha(out / "protocol.json"))
    (out / "status.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()

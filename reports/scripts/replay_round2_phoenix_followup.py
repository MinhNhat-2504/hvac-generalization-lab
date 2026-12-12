"""Windows-compatible Phoenix diagnostic replay of frozen P7 policies."""
import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
SIM = REPO / "experiments/round2/baselines_20261202_v2"
P7 = REPO / "experiments/round2/elreyleon_r3_20261209"
OUT = REPO / "experiments/round2/r2_followup_20261211/replay"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    protocol = read(P7 / "protocol.json")
    cohort = read(P7 / "cohort.json")
    assert cohort["protocol_sha256"] == sha(P7 / "protocol.json")
    for name, expected in protocol["sources"].items():
        assert sha(REPO / name) == expected, name
    for name, expected in cohort["files"].items():
        assert sha(SIM / name) == expected, name
    for name in ("elreyleon", "hot_loop_full"):
        model = protocol[name]
        assert sha(REPO / model["path"]) == model["sha256"]
    return protocol


def serial(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def task(building, arm, steps):
    import numpy as np
    from numba import njit
    import run_public_benchmark as benchmark
    import elreyleon_guards as guards
    import elreyleon_guards_r3 as r3

    protocol = verify()
    frozen = read(P7 / "p7" / arm / f"{building}__phoenix_6.json")
    folder_out = OUT / arm / building
    receipt = folder_out / ("summary.json" if steps == 8640 else f"smoke{steps}.json")
    if receipt.exists():
        old = read(receipt)
        assert old["runner_sha256"] == sha(Path(__file__))
        assert old["status"] in ("complete_verified", "smoke_complete")
        return
    folder_out.mkdir(parents=True, exist_ok=True)
    benchmark.STUB = OUT / "stub"
    benchmark.ensure_stub()
    model = protocol["hot_loop_full" if arm == "hot_loop_full" else "elreyleon"]
    cls = benchmark.load_notebook_policy(REPO / model["path"])
    if arm == "g_m1_r2":
        cls = guards.make(cls, ("M1", "R2"))
    elif arm == "g_m1_r3":
        cls = r3.make(cls)

    os.chdir(SIM)
    sys.path.insert(0, str(SIM))
    from smart_buildings import evaluate as ev

    @njit
    def seed_numba(seed):
        np.random.seed(seed)

    random.seed(20261202)
    np.random.seed(20261202)
    seed_numba(20261202)
    case = frozen["case"]
    folder = SIM / case["scenarios"] / building / "phoenix_6"
    env = ev.load_hybrid_environment(folder / "config.gin")
    spec = env.action_spec()
    metadata = ev.create_building_meta_data(env, folder)
    policy = cls(metadata, spec)
    obs, _ = env.reset()
    base_name = "trace" if steps == 8640 else f"smoke{steps}"
    trace = folder_out / f"{base_name}.jsonl.gz"
    partial = trace.with_suffix(".partial")
    means = dict(loss=0.0, comfort=0.0, energy_carbon=0.0)
    start = time.monotonic()
    write(folder_out / "fields.json", {"observation_field_names": metadata["observation_field_names"],
                                     "policy_zones": list(getattr(policy, "zones", [])),
                                     "device_to_zone": {device: str(z.zone_id) for z in env.building.zones for device in z.devices},
                                     "alignment": "Observation and policy state before env.step; reward and zone truth after env.step",
                                     "time_basis": "simulator timestamp; no local timezone conversion"})
    with gzip.open(partial, "wt", encoding="utf-8") as handle:
        for i in range(steps):
            before = np.array(obs, copy=True)
            action = policy.get_action(obs)
            valid = ev.validate_action(action, spec)
            state = {
                name: getattr(policy, name)
                for name in ("released", "price_scale", "guard_stats", "debug", "confirmed", "vetoed")
                if hasattr(policy, name)
            }
            # Serialize immediately so mutable policy arrays cannot change before writing.
            state = json.loads(json.dumps(state, default=serial))
            obs, reward, done, truncated, _ = env.step(valid)
            assert not done and not truncated
            info, response = env.get_reward_info_and_response()
            comfort = -.6 * float(response.normalized_productivity_regret)
            energy = .2 * float(response.normalized_energy_cost)
            carbon = .2 * float(response.normalized_carbon_emission)
            means["loss"] -= float(reward)
            means["comfort"] += comfort
            means["energy_carbon"] += energy + carbon
            zone_truth = {
                str(zone): {
                    "people": float(z.average_occupancy),
                    "temperature": float(z.zone_air_temperature),
                    "heat_setpoint": float(z.heating_setpoint_temperature),
                    "cool_setpoint": float(z.cooling_setpoint_temperature),
                }
                for zone, z in info.zone_reward_infos.items()
            }
            row = dict(step=i, epoch=float(info.start_timestamp.seconds),
                       observation=before, action=valid, state=state, zone_truth=zone_truth,
                       loss=-float(reward), comfort=comfort, energy=energy, carbon=carbon)
            handle.write(json.dumps(row, default=serial, allow_nan=False) + "\n")
            if (i + 1) % 288 == 0:
                write(folder_out / "progress.json", dict(step=i + 1, total=steps, seconds=time.monotonic() - start))
    actual = {key: value / steps for key, value in means.items()}
    stats = dict(getattr(policy, "guard_stats", {}))
    result = dict(status="smoke_complete", steps=steps, case=case, arm=arm, means=actual,
                  guard_stats=stats, seconds=time.monotonic() - start,
                  runner_sha256=sha(Path(__file__)), protocol_sha256=sha(P7 / "protocol.json"))
    if steps == 8640:
        delta = {key: actual[key] - frozen["means"][key] for key in means}
        result.update(mean_difference=delta, frozen_guard_stats=frozen["guard_stats"])
        if max(abs(v) for v in delta.values()) > 1e-9 or stats != frozen["guard_stats"]:
            result["status"] = "parity_failed"
            write(folder_out / "parity_failure.json", result)
            raise RuntimeError(f"Frozen episode mismatch: {delta}")
        assert int(getattr(policy, "controller_errors", 0)) == 0
        assert int(getattr(policy, "stats", {}).get("guarded_steps", 0)) == 0
        result["status"] = "complete_verified"
    partial.replace(trace)
    result["trace_sha256"] = sha(trace)
    write(receipt, result)
    print(arm, building, result["status"], actual, flush=True)


def run():
    import psutil
    jobs = [(b, a) for b in ("building_2026120933", "building_2026120936")
            for a in ("g_m1_r2", "elreyleon", "hot_loop_full", "g_m1_r3")]
    OUT.mkdir(parents=True, exist_ok=True)
    for index, (building, arm) in enumerate(jobs):
        if psutil.virtual_memory().available < 1.5 * 2**30:
            write(OUT / "status.json", dict(status="waiting_for_ram", completed=index, total=len(jobs)))
            while psutil.virtual_memory().available < 1.5 * 2**30:
                time.sleep(30)
        write(OUT / "status.json", dict(status="running", completed=index, total=len(jobs), arm=arm, building=building))
        with (OUT / "scheduler.log").open("a", encoding="utf-8") as log:
            process = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--task", building, arm],
                cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        if process.returncode:
            write(OUT / "status.json", dict(status="failed", completed=index, total=len(jobs), arm=arm, building=building))
            raise RuntimeError("Replay failed; see scheduler.log")
    write(OUT / "status.json", dict(status="complete_verified", completed=len(jobs), total=len(jobs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", nargs=2, metavar=("BUILDING", "ARM"))
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--steps", type=int, choices=(48, 288, 8640), default=8640)
    args = parser.parse_args()
    if args.run:
        run()
    else:
        task(*args.task, args.steps)

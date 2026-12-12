"""P5 paired cold-climate transfer confirmation for the locked K4-2 policy."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import energy_campaign_worker as worker
import run_public_benchmark as benchmark
import run_round2_k4_needed_early_soon as prior
import run_round2_baselines as baselines

OUT = prior.ROOT / "k4_p5_20261207"
SCENARIOS = Path("smart_buildings/holdout_k4_p5_20261207")
GENERATOR = worker.REPO / "hvaclab/holdout.py"
SCRIPT = Path(__file__).resolve()
SEED_START = 2026120800
SEED_ATTEMPTS = 30
BUILDING_COUNT = 6
WEATHERS = ("fairbanks_2", "atlanta_4")


def protocol():
    prior.check_lock()
    base_model = worker.read(prior.OUT / "protocol.json")["base_model"]
    assert worker.sha(worker.REPO / base_model["path"]) == base_model["sha256"]
    review = prior.OUT / "review.json"
    prior_result = worker.read(review)
    assert all(r["summary"]["passed"] for r in prior_result.values())
    sources = (SCRIPT, GENERATOR, Path(baselines.__file__), Path(prior.__file__))
    weather_inputs = [
        worker.ROOT / "smart_buildings/weather" / rel
        for rel in [*(w + ".yaml" for w in WEATHERS), "csv/fairbanks.csv", "csv/atlanta.csv"]
    ]
    return dict(
        parent_protocol_sha256=worker.sha(prior.OUT / "protocol.json"),
        parent_review_sha256=worker.sha(review),
        manifest_sha256=worker.sha(worker.ROOT / "manifest.json"),
        base_notebook_sha256=base_model["sha256"],
        sources={p.relative_to(worker.REPO).as_posix(): worker.sha(p) for p in sources},
        weather_inputs={p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in weather_inputs},
        seed_start=SEED_START, seed_attempts=SEED_ATTEMPTS,
        buildings=BUILDING_COUNT, weather=list(WEATHERS), scenarios=SCENARIOS.as_posix(),
        steps=8640, reset_seed=20261202,
        primary="Unchanged K4-2 vs exact frozen hot_loop_full. Pooled change <= -1%; every case <= +3%.",
        secondary="Per-climate loss, comfort, gas, activation and leave-one-building-out sensitivity.",
        selection="First six structurally valid seeds in ascending order. No episode-based replacement.",
        scope="New generated geometry, known public weather. Fixed paired evaluation on two climates.",
    )


def lock():
    path = OUT / "protocol.json"
    expected = protocol()
    if path.exists():
        existing = worker.read(path)
        existing.pop("locked_at")
        assert existing == expected, "P5 protocol or frozen inputs changed"
    else:
        for root in {worker.REPO, worker.ROOT}:
            assert not (root / SCENARIOS).exists()
            stems = {p.stem for p in (root / "smart_buildings").rglob("building_20261208*")}
            reserved = {f"building_{s}" for s in range(SEED_START, SEED_START + SEED_ATTEMPTS)}
            assert not stems.intersection(reserved), "Seed already materialized"
        worker.write(path, dict(expected, locked_at=datetime.now(timezone.utc).isoformat()))
    return worker.sha(path)


def generate(protocol_hash):
    receipt = OUT / "cohort.json"
    if receipt.exists():
        return verify_cohort(protocol_hash)
    target = worker.ROOT / SCENARIOS
    started = OUT / "generation_started.json"
    assert not started.exists() and not target.exists(), "Inspect partial generation before resuming"
    baselines.check(worker.ROOT)
    worker.write(started, dict(protocol_sha256=protocol_hash))
    original_cwd = Path.cwd()
    try:
        os.chdir(worker.ROOT)
        sys.path.insert(0, str(worker.ROOT))
        helper = worker.load("p5_holdout", GENERATOR)
        buildings = helper.build_valid_set(SEED_START, BUILDING_COUNT, list(WEATHERS),
                                           SCENARIOS, max_attempts=SEED_ATTEMPTS)
    finally:
        os.chdir(original_cwd)
    assert len(buildings) == BUILDING_COUNT, "Incomplete P5 cohort"
    cases = [dict(building=b, weather=w, scenarios=SCENARIOS.as_posix())
             for b in buildings for w in WEATHERS]
    paths = [p for p in target.rglob("*") if p.is_file()]
    paths.extend(worker.ROOT / "smart_buildings/buildings" / (b + ".yaml") for b in buildings)
    for case in cases:
        assert (target / case["building"] / case["weather"] / "config.gin").is_file()
    files = {p.relative_to(worker.ROOT).as_posix(): worker.sha(p) for p in sorted(paths)}
    worker.write(receipt, dict(protocol_sha256=protocol_hash, buildings=buildings, cases=cases, files=files))
    print("P5_COHORT_LOCKED", *buildings, flush=True)
    return cases


def verify_cohort(protocol_hash):
    cohort = worker.read(OUT / "cohort.json")
    assert cohort["protocol_sha256"] == protocol_hash
    for name, digest in cohort["files"].items():
        assert worker.sha(worker.ROOT / name) == digest, name
    return cohort["cases"]


def setup():
    benchmark.OUT = OUT
    benchmark.STUB = OUT / "stub"
    benchmark.SCRIPT = SCRIPT


def run_worker(path):
    setup()
    task = worker.read(path)
    cases = verify_cohort(lock())
    assert {k: task[k] for k in ("building", "weather", "scenarios")} in cases
    if path.parent.parent.name == prior.ARM:
        load_policy = benchmark.load_notebook_policy
        benchmark.load_notebook_policy = lambda notebook: prior.k4_early_soon.make_early_soon(load_policy(notebook))

        class Counted(benchmark.Wrapped):
            def get_action(self, obs):
                action = self.inner.get_action(obs)
                self.changed_steps = self.inner.early_soon_steps
                return action

        benchmark.Wrapped = Counted
    benchmark.worker(path)


def pooled(rows):
    return 100 * (sum(r["loss"] for r in rows) / sum(r["baseline_loss"] for r in rows) - 1)


def total(rows, field):
    return sum(float(row[field]) for row in rows)


def review(cases):
    pairs = []
    for case in cases:
        task = prior.task_for(case)
        key = worker.key(task)
        paths = [OUT / arm / "jobs" / (key + ".csv") for arm in (prior.BASE, prior.ARM)]
        if not all(p.with_suffix(".json").is_file() for p in paths):
            continue
        (base, ref), (candidate, actual) = map(prior.trace, paths)
        assert base["task"] == candidate["task"] == task
        assert all((a["epoch"], a["occupancy"]) == (b["epoch"], b["occupancy"])
                   for a, b in zip(ref, actual))
        baseline_loss, loss = -total(ref, "reward"), -total(actual, "reward")
        gas_fields = ("boiler_gas_weighted_energy", "boiler_gas_weighted_carbon")
        pairs.append(dict(
            case, baseline_loss=baseline_loss, loss=loss,
            change_pct=100 * (loss / baseline_loss - 1),
            comfort_delta=total(actual, "comfort") - total(ref, "comfort"),
            gas_delta=sum(total(actual, f) - total(ref, f) for f in gas_fields),
            activation_steps=candidate["policy_counts"]["changed_steps"],
        ))

    complete = len(pairs) == len(cases)
    summary = None
    if pairs:
        by_climate = {}
        for weather in WEATHERS:
            group = [r for r in pairs if r["weather"] == weather]
            if group:
                by_climate[weather] = dict(n=len(group), change_pct=pooled(group),
                                           comfort_delta=sum(r["comfort_delta"] for r in group),
                                           gas_delta=sum(r["gas_delta"] for r in group))
        worst = max(pairs, key=lambda r: r["change_pct"])
        summary = dict(pooled_change_pct=pooled(pairs), worst_case=worst, by_climate=by_climate,
                       passed=(pooled(pairs) <= -1 and worst["change_pct"] <= 3) if complete else None)
        if complete:
            summary["leave_one_building_out_pct"] = {
                b: pooled([r for r in pairs if r["building"] != b])
                for b in sorted({r["building"] for r in pairs})
            }
    result = dict(status="complete_verified" if complete else "partial", paired=len(pairs),
                  total_pairs=len(cases), summary=summary, cases=pairs)
    worker.write(OUT / "review.json", result)
    return result


def run():
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "scheduler.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_hash = lock()
        cases = generate(protocol_hash)
        setup()
        model = worker.read(prior.OUT / "protocol.json")["base_model"]
        plan = dict(models={prior.BASE: model, prior.ARM: model}, cases=cases,
                    protocol_sha256=protocol_hash, cohort_sha256=worker.sha(OUT / "cohort.json"))
        path = OUT / "plan.json"
        if path.exists():
            assert worker.read(path) == plan, "Run plan changed"
        else:
            worker.write(path, plan)
        benchmark.run(smoke=True, workers=1)
        print("P5_SMOKE_VERIFIED", flush=True)
        benchmark.run(smoke=False, workers=2)
        print("P5_PAIRED_REVIEW", review(cases)["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=("lock", "launch", "run", "review"))
    parser.add_argument("--task", type=Path)
    args = parser.parse_args()
    if args.task:
        run_worker(args.task.resolve())
    elif args.command == "lock":
        print("P5_PROTOCOL_LOCKED", lock())
    elif args.command == "launch":
        lock()
        with (OUT / "scheduler.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", str(SCRIPT), "run"], cwd=worker.REPO,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            )
        print("P5_SCHEDULER_PID", process.pid)
    elif args.command == "run":
        run()
    else:
        result = review(verify_cohort(lock()))
        print(result["status"], result["paired"], "/", result["total_pairs"])


if __name__ == "__main__":
    main()

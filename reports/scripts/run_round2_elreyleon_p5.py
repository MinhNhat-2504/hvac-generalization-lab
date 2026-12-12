"""Frozen elreyleon policy on the existing 12-case P5 geometry cohort."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import run_round2_elreyleon_transfer as transfer
import run_round2_k4_needed_early_soon as k4

benchmark = transfer.benchmark
worker = transfer.worker
rescan = transfer.rescan
ARM = transfer.ARM
ROOT = transfer.ROOT
P5 = ROOT / "k4_p5_20261207"
OUT = ROOT / "elreyleon_p5_20261208"
SCRIPT = Path(__file__).resolve()
CONTROLS = ("hot_loop_full", k4.ARM)


def lock():
    prior = worker.read(transfer.OUT / "plan.json")
    model = prior["models"][ARM]
    assert worker.sha(worker.REPO / model["path"]) == model["sha256"]
    cohort = worker.read(P5 / "cohort.json")
    assert cohort["protocol_sha256"] == worker.sha(P5 / "protocol.json")
    assert worker.read(P5 / "status.json")["status"] == "complete_verified"
    cases = cohort["cases"]
    keys = {(c["building"], c["weather"]) for c in cases}
    assert len(cases) == len(keys) == 12
    assert keys == {(b, w) for b in cohort["buildings"] for w in ("fairbanks_2", "atlanta_4")}
    assert {c["building"] for c in cases}.isdisjoint(c["building"] for c in prior["cases"])
    controls = {}
    for case in cases:
        key = worker.key(transfer.task_for(case))
        for arm in CONTROLS:
            path = P5 / arm / "jobs" / (key + ".json")
            r = worker.read(path)
            assert r["status"] == "complete_verified" and r["task"] == transfer.task_for(case)
            assert worker.sha(path.with_suffix(".csv")) == r["trace_sha256"]
            controls[path.relative_to(P5).as_posix()] = worker.sha(path)
    plan = dict(models={ARM: model}, cases=cases, criteria=transfer.CRITERIA,
                p5_cohort_sha256=worker.sha(P5 / "cohort.json"),
                transfer_plan_sha256=worker.sha(transfer.OUT / "plan.json"),
                control_receipts=controls, runner_sha256=worker.sha(SCRIPT),
                scope="Frozen public notebook on the existing P5 cohort. No tuning. Descriptive comparison with K4-2 and the locked gate versus Hot Loop Full.")
    file = OUT / "plan.json"
    if file.exists():
        assert worker.read(file) == plan, "P5 plan changed"
    else:
        worker.write(file, plan)
    return plan


def review(plan):
    rows = []
    for case in plan["cases"]:
        key = worker.key(transfer.task_for(case))
        path = OUT / ARM / "jobs" / (key + ".csv")
        candidate, trace = k4.trace(path)
        assert candidate["task"] == transfer.task_for(case)
        row = dict(case, candidate=candidate["means"]["loss"], candidate_comfort=candidate["means"]["comfort"])
        for arm in CONTROLS:
            rel = f"{arm}/jobs/{key}.json"
            assert worker.sha(P5 / rel) == plan["control_receipts"][rel]
            ref, matched = k4.trace((P5 / rel).with_suffix(".csv"))
            assert all((a["epoch"], a["occupancy"]) == (b["epoch"], b["occupancy"])
                       for a, b in zip(trace, matched))
            row[arm] = ref["means"]["loss"]
            row[f"{arm}_comfort"] = ref["means"]["comfort"]
        row["change_pct"] = 100 * (row["candidate"] / row["hot_loop_full"] - 1)
        rows.append(row)

    def summary(group):
        total = sum(r["candidate"] for r in group)
        return {arm: 100 * (total / sum(r[arm] for r in group) - 1) for arm in CONTROLS}

    pooled = summary(rows)
    worst = max(rows, key=lambda r: r["change_pct"])
    by_weather = {w: summary([r for r in rows if r["weather"] == w])
                  for w in ("fairbanks_2", "atlanta_4")}
    criteria = plan["criteria"]
    worker.write(OUT / "review.json", dict(status="complete_verified", completed=len(rows),
                 pooled_change_pct=pooled, by_weather=by_weather, worst_vs_hot_loop=worst, cases=rows,
                 passed=pooled["hot_loop_full"] <= criteria["pooled_change_pct_max"]
                 and worst["change_pct"] <= criteria["case_change_pct_max"]))
    print("ELREYLEON_P5_REVIEW", pooled, worst["change_pct"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=("launch", "run"))
    parser.add_argument("--task", type=Path)
    args = parser.parse_args()
    benchmark.OUT, benchmark.STUB, benchmark.SCRIPT = OUT, OUT / "stub", SCRIPT
    if args.task:
        cohort_path = P5 / "cohort.json"
        plan = worker.read(OUT / "plan.json")
        assert worker.sha(cohort_path) == plan["p5_cohort_sha256"]
        task = worker.read(args.task)
        scenario = f'{task["scenarios"]}/{task["building"]}/{task["weather"]}/'
        cohort = worker.read(cohort_path)
        for name, digest in cohort["files"].items():
            if name.startswith(scenario):
                assert worker.sha(worker.ROOT / name) == digest, name
        benchmark.load_notebook_policy = rescan.load_policy
        benchmark.worker(args.task.resolve())
    elif args.command == "launch":
        lock()
        with (OUT / "scheduler.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "run"], cwd=worker.REPO,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True,
                                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                             MKL_NUM_THREADS="1"))
        print("ELREYLEON_P5_PID", proc.pid)
    else:
        with (OUT / "scheduler.lock").open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = lock()
            benchmark.run(smoke=True, workers=1)
            benchmark.run(smoke=False, workers=2)
            review(plan)


if __name__ == "__main__":
    main()

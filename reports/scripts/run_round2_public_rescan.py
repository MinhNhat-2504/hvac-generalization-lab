"""Run two reviewed public Kaggle notebooks on the existing ten-case screen."""

import argparse
import ast
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import base64

import run_public_benchmark as benchmark

worker = benchmark.b
ROOT = worker.REPO / "experiments/round2"
OUT = ROOT / "public_rescan_20261208"
OLD = ROOT / "public_benchmark_20261206"
K4 = ROOT / "k4_needed_early_soon_20261207"
SCRIPT = Path(__file__).resolve()
SLUGS = {
    "elreyleon": "alifeofavibecoder",
    "vietnguyen1004": "smart-buildings-cpu-b-occupancy-explained",
}


def code(path):
    return {i: "".join(c["source"]) for i, c in enumerate(worker.read(path)["cells"])
            if c["cell_type"] == "code"}


def cpu_b_files(path):
    tree = ast.parse(code(path)[4])
    hashes = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "CORE_SHA256" for t in n.targets))
    core = path.parent / "dependency/cpu-b-conditional-hotwater-20261022"
    for name, expected in hashes.items():
        f = (core / name).resolve()
        assert f.is_relative_to(core.resolve()) and worker.sha(f) == expected, name
    return core, hashes


def lock_plan():
    original = worker.read(OLD / "plan.json")
    models = {}
    for owner, slug in SLUGS.items():
        path = OUT / "notebooks" / owner / (slug + ".ipynb")
        cells = code(path)
        for i, source in cells.items():
            compile(source, f"{slug}:{i}", "exec")
        dependencies = {}
        if owner == "vietnguyen1004":
            _, dependencies = cpu_b_files(path)
            tree = ast.parse(cells[16])
            encoded = next(ast.literal_eval(n.args[0]) for n in ast.walk(tree)
                           if isinstance(n, ast.Call) and ast.unparse(n.func) == "base64.b64decode")
            with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(encoded, validate=True))) as archive:
                payload = archive.read(2_000_001)
            assert len(payload) <= 2_000_000 and len(json.loads(payload)["trees"]) == 250
        models[owner] = dict(kind="notebook", path=path.relative_to(worker.REPO).as_posix(),
                             sha256=worker.sha(path), dependencies=dependencies)
    plan = dict(models=models, cases=original["cases"], runner_sha256=worker.sha(SCRIPT),
                harness_sha256=worker.sha(benchmark.__file__), worker_sha256=worker.sha(worker.__file__),
                original_plan_sha256=worker.sha(OLD / "plan.json"),
                scope="Exposed development comparison. Notebook policies unchanged. Network-isolated workers.")
    file = OUT / "plan.json"
    if file.exists():
        assert worker.read(file) == plan, "Frozen benchmark plan or inputs changed"
    else:
        worker.write(file, plan)
    return plan


def load_policy(path):
    sys.path.insert(0, str(benchmark.STUB))
    owner = path.parent.name
    module = types.ModuleType("reviewed_public_policy")
    sys.modules[module.__name__] = module
    scope = vars(module)
    scope["DATA_ROOT"] = worker.ROOT
    scope["COMPETITION_DATA_FOLDER"] = str(worker.ROOT)
    skip = {1}
    if owner == "vietnguyen1004":
        core, hashes = cpu_b_files(path)
        assert hashes == worker.read(OUT / "plan.json")["models"][owner]["dependencies"]
        sys.path.insert(0, str(core))
        scope.update(PROJECT=core, base64=base64)
        skip = {3, 4}
    for index, source in code(path).items():
        if index not in skip:
            exec(compile(source, f"{path.name}:{index}", "exec"), scope)
    return scope["SubmissionPolicy"]


def review(plan):
    stages = worker.read(K4 / "review.json")
    k4_rows = {(r["building"], r["weather"]): r for r in stages["gate"]["cases"]}
    comparison = {}
    for owner in SLUGS:
        rows = []
        for case in plan["cases"]:
            key = worker.key(dict(case, group="bench", arm="nb", steps=8640))
            fp = OUT / owner / "jobs" / (key + ".json")
            if fp.exists():
                r = worker.read(fp)
                assert r["status"] == "complete_verified"
                assert worker.sha(fp.with_suffix(".csv")) == r["trace_sha256"]
                ref = k4_rows[case["building"], case["weather"]]
                rows.append(dict(case=case, mean_loss=r["means"]["loss"],
                                 hot_loop_mean=ref["base"] / 8640, k4_mean=ref["loss"] / 8640))
        total = sum(r["mean_loss"] for r in rows)
        comparison[owner] = dict(cases=rows, completed=len(rows), total=len(plan["cases"]))
        if rows:
            comparison[owner].update(change_vs_hot_loop_pct=100 * (total / sum(r["hot_loop_mean"] for r in rows) - 1),
                                     change_vs_k4_pct=100 * (total / sum(r["k4_mean"] for r in rows) - 1))
    worker.write(OUT / "review.json", comparison)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", type=Path)
    group.add_argument("--launch", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    benchmark.OUT, benchmark.SCRIPT, benchmark.STUB = OUT, SCRIPT, OUT / "stub"
    if args.task:
        benchmark.load_notebook_policy = load_policy
        benchmark.worker(args.task.resolve())
    elif args.launch:
        lock_plan()
        with (OUT / "scheduler.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "--run"], cwd=worker.REPO,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True,
                                       env=dict(os.environ, OPENBLAS_NUM_THREADS="1",
                                                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        print("RESCAN_SCHEDULER_PID", process.pid)
    else:
        with (OUT / "scheduler.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = lock_plan()
            benchmark.run(smoke=True, workers=1)
            benchmark.run(smoke=False, workers=2)
            review(plan)


if __name__ == "__main__":
    main()

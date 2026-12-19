"""Read-only factorial attribution and benchmark reporting, separate from workers.

No pooled attribution or candidate ranking is produced from incomplete cohorts.
Watch mode writes local reports only; it never edits protocols or controllers.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments/round2/two_track_20261212"
COMPONENTS = ("loss", "comfort", "energy_carbon")
ARMS = ("elreyleon", "m1", "r2", "m1_r2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def validate_means(means):
    means = dict(means)
    if "energy" in means and "carbon" in means:
        combined = means["energy"] + means["carbon"]
        if "energy_carbon" in means:
            assert math.isclose(means["energy_carbon"], combined, abs_tol=1e-7)
        else:
            means["energy_carbon"] = combined
    assert all(math.isfinite(means[k]) for k in COMPONENTS)
    assert means["loss"] > 0
    assert math.isclose(means["loss"], means["comfort"] + means["energy_carbon"], abs_tol=1e-7)
    return {k: means[k] for k in COMPONENTS}


def pooled_pct(candidate, reference):
    return 100 * (sum(candidate) / sum(reference) - 1)


def attribution(rows, expected=6):
    result = dict(completed_cases=len(rows), total_cases=expected, complete=len(rows) == expected,
                  scope="Purposefully selected exposed diagnostic cases, not independent confirmation.",
                  cases=rows, pooled=None)
    if not result["complete"]:
        return result
    totals = {a: {k: sum(r["means"][a][k] for r in rows) for k in COMPONENTS} for a in ARMS}
    denominator = totals["elreyleon"]["loss"]
    comparisons = {}
    for name, candidate, reference in (
        ("m1_alone", "m1", "elreyleon"), ("r2_alone", "r2", "elreyleon"),
        ("combined", "m1_r2", "elreyleon"), ("r2_added_to_m1", "m1_r2", "m1"),
        ("m1_added_to_r2", "m1_r2", "r2"),
    ):
        comparisons[name] = dict(
            candidate=candidate, reference=reference,
            loss_change_pct=100 * (totals[candidate]["loss"] / totals[reference]["loss"] - 1),
            component_delta_pp_of_original_loss={k: 100 * (totals[candidate][k] - totals[reference][k]) / denominator for k in COMPONENTS})
    interaction = {k: 100 * (totals["m1_r2"][k] - totals["m1"][k] - totals["r2"][k] + totals["elreyleon"][k]) / denominator for k in COMPONENTS}
    result["pooled"] = dict(comparisons=comparisons, interaction_pp_of_original_loss=interaction,
                            interpretation="Negative deltas improve loss. Interaction is combined minus M1 minus R2 plus original; it is not R2's standalone contribution.")
    return result


def benchmark_summary(rows, expected=10):
    result = dict(completed_cases=len(rows), total_cases=expected, complete=len(rows) == expected, cases=rows)
    if not result["complete"]:
        return result
    pooled = pooled_pct([r["candidate"]["loss"] for r in rows], [r["reference"]["loss"] for r in rows])
    worst = max(100 * (r["candidate"]["loss"] / r["reference"]["loss"] - 1) for r in rows)
    climates = sorted({r["case"]["weather"].rsplit("_", 1)[0] for r in rows})
    result.update(pooled_vs_m1_r2_pct=pooled, worst_vs_m1_r2_pct=worst,
                  passed=pooled <= -1 and worst <= 3,
                  component_delta_pp_of_reference_loss={
                      k: 100 * sum(r["candidate"][k] - r["reference"][k] for r in rows) / sum(r["reference"]["loss"] for r in rows)
                      for k in COMPONENTS},
                  by_climate={c: pooled_pct([r["candidate"]["loss"] for r in rows if r["case"]["weather"].startswith(c + "_")],
                                           [r["reference"]["loss"] for r in rows if r["case"]["weather"].startswith(c + "_")]) for c in climates})
    return result


def collect():
    protocol_path = OUT / "protocol.json"
    protocol = read(protocol_path)
    protocol_sha = sha(protocol_path)
    for relative, expected in protocol["sources"].items():
        assert sha(REPO / relative) == expected, relative
    provenance = {"protocol.json": protocol_sha}

    def cached(reference):
        path = REPO / reference["path"]
        assert sha(path) == reference["sha256"]
        receipt = read(path)
        assert receipt["status"] == "complete_verified"
        provenance[reference["path"]] = reference["sha256"]
        return validate_means(receipt["means"])

    def result(stage, arm, case):
        path = OUT / stage / arm / (case["building"] + "__" + case["weather"]) / "summary.json"
        if not path.exists():
            return None
        receipt = read(path)
        assert receipt["status"] == "complete_verified" and receipt["steps"] == 8640
        assert receipt["protocol_sha256"] == protocol_sha
        assert receipt["case"] == case and receipt["arm"] == arm and receipt["stage"] == stage
        provenance[path.relative_to(REPO).as_posix()] = sha(path)
        return validate_means(receipt["means"])

    rows = []
    new_episodes = 0
    for item in protocol["attribution"]:
        values = {a: cached(r) for a, r in item["references"].items()}
        for a in ("m1", "r2"):
            values[a] = result("attribution", a, item["case"])
            new_episodes += values[a] is not None
        if all(v is not None for v in values.values()):
            rows.append(dict(case=item["case"], means=values))
    attr = attribution(rows, len(protocol["attribution"]))
    attr.update(new_episodes_complete=new_episodes, new_episodes_total=2 * len(protocol["attribution"]))
    benchmarks = {}
    for arm in protocol["models"]:
        rows = []
        for item in protocol["benchmark"]:
            candidate = result("benchmark", arm, item["case"])
            reference = cached(item["references"]["m1_r2"]) if item["references"]["m1_r2"] else result("benchmark", "m1_r2", item["case"])
            if candidate is not None and reference is not None:
                rows.append(dict(case=item["case"], candidate=candidate, reference=reference,
                                 elreyleon=cached(item["references"]["elreyleon"])))
        summary = benchmark_summary(rows, len(protocol["benchmark"]))
        failure = OUT / (arm + "_failure.json")
        if failure.exists():
            summary["excluded"] = read(failure)
        summary["inference_scope"] = protocol["models"][arm]["inference"]
        summary["full_notebook_action_parity_verified"] = protocol["models"][arm]["full_notebook_action_parity_verified"]
        benchmarks[arm] = summary
    settled = all(b["complete"] or "excluded" in b for b in benchmarks.values())
    ranked = sorted((a for a, b in benchmarks.items() if b.get("passed") and "excluded" not in b),
                    key=lambda a: (benchmarks[a]["pooled_vs_m1_r2_pct"], benchmarks[a]["worst_vs_m1_r2_pct"], a)) if settled else []
    report = dict(generated_at=datetime.now(timezone.utc).isoformat(), attribution=attr, benchmark=benchmarks,
                  benchmark_settled=settled, passing_benchmark_ranking=ranked,
                  next_action="Inspect the leading passing snapshot's mechanism and inference parity before locking one improvement; no automatic promotion." if ranked else
                              "Retain M1+R2. Wait for complete benchmark results." if not settled else
                              "No snapshot passed the locked screen. Retain M1+R2 and diagnose per-climate loss before proposing a change.",
                  provenance=provenance)
    status = read(OUT / "status.json")
    report["queue_status"] = status
    if status["status"] == "failed":
        report["next_action"] = "Queue failed; inspect the recorded worker failure before resuming. No selection from partial results."
    folder = OUT / "analysis"
    write(folder / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Two-track analysis", "", f"Attribution: {new_episodes}/{2 * len(protocol['attribution'])} new episodes; {attr['completed_cases']}/{attr['total_cases']} matched four-arm cases.",
             "Exposed diagnostic sample; not fresh confirmation.", ""]
    if attr["pooled"] is None:
        lines.append("Pooled attribution withheld until every predeclared case is complete.")
    else:
        lines += ["| Comparison | Loss change vs its reference | Comfort delta (pp of original total loss) | Energy/carbon delta (pp) |", "|---|---:|---:|---:|"]
        for name, value in attr["pooled"]["comparisons"].items():
            d = value["component_delta_pp_of_original_loss"]
            lines.append(f"| {name} | {value['loss_change_pct']:+.4f}% | {d['comfort']:+.4f} | {d['energy_carbon']:+.4f} |")
        lines += ["", "Factorial interaction (pp of original total loss): " + json.dumps(attr["pooled"]["interaction_pp_of_original_loss"])]
    lines += ["", "## Public benchmark", ""]
    for arm, value in benchmarks.items():
        lines.append(f"- {arm}: {value['completed_cases']}/{value['total_cases']} matched full cases. " +
                     (f"Pooled {value['pooled_vs_m1_r2_pct']:+.4f}%; worst {value['worst_vs_m1_r2_pct']:+.4f}%; passed={value['passed']}." if value['complete'] else "No pooled conclusion."))
    lines += ["", report["next_action"], "", "This reporter never changes source/protocol, starts simulations, uploads, submits or publishes a paper."]
    write(folder / "summary.md", "\n".join(lines) + "\n")
    return report


def watch():
    import msvcrt
    folder = OUT / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "watch.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if not lock.tell():
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        while True:
            report = collect()
            status = read(OUT / "status.json")
            if report["attribution"]["complete"] and report["benchmark_settled"]:
                return
            if status["status"] in ("failed", "complete_verified", "complete_with_exclusions"):
                return
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    watch() if args.watch else collect()

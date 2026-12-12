"""Paired percentile bootstrap for Round Two complete building cohorts."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


def read_cohort(report, cohort):
    if cohort == "h3":
        rows = report["rows"]
        if report["complete"] != report["n"] or len(rows) != report["n"] or report["stopped_early"]:
            raise ValueError("H3 report is incomplete")
        return [(*row["case"].split("__", 1), row["h3"], row["v12"]) for row in rows]
    if cohort == "k4-27":
        stage = report["newbuilding"]
        rows = stage["cases"]
        if stage["completed"] != stage["total"] or len(rows) != stage["total"]:
            raise ValueError("K4-2 confirmation report is incomplete")
        return [(r["building"], r["weather"], r["loss"], r["base"]) for r in rows]
    rows = report["cases"]
    if report["status"] != "complete_verified" or len(rows) != report["total_pairs"]:
        raise ValueError("P5 paired report is incomplete")
    if report["paired"] != len(rows):
        raise ValueError("P5 paired count mismatch")
    return [(r["building"], r["weather"], r["loss"], r["baseline_loss"]) for r in rows]


def percentile(sorted_values, fraction):
    index = (len(sorted_values) - 1) * fraction
    lower = int(index)
    weight = index - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[math.ceil(index)] * weight


def estimate(rows, trials, seed):
    groups = defaultdict(dict)
    for building, weather, candidate, reference in rows:
        if (not building or not weather or weather in groups[building] or
                not math.isfinite(candidate) or not math.isfinite(reference) or
                candidate < 0 or reference <= 0):
            raise ValueError(f"Invalid or duplicate pair {building}/{weather}")
        groups[building][weather] = candidate, reference
    if len(groups) < 2 or trials < 1000:
        raise ValueError("At least two buildings and 1,000 replicates are required")
    if len({frozenset(cluster) for cluster in groups.values()}) != 1:
        raise ValueError("Buildings must share the fixed weather design")

    sums = [tuple(map(sum, zip(*groups[b].values()))) for b in sorted(groups)]

    def change(sample):
        candidate, reference = map(sum, zip(*sample))
        return 100 * (candidate / reference - 1)

    rng = random.Random(seed)
    values = sorted(change(rng.choices(sums, k=len(sums))) for _ in range(trials))
    return dict(pairs=len(rows), buildings=len(groups), trials=trials, seed=seed,
                pooled_change_pct=change(sums),
                percentile_95_ci_pct=[percentile(values, p) for p in (.025, .975)],
                resamples_with_nonnegative_change=sum(x >= 0 for x in values) / trials,
                scope="Paired cluster resampling by building; fixed weather windows. Descriptive with few clusters.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("h3", "k4-27", "p5"))
    parser.add_argument("review", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    raw = args.review.read_bytes()
    result = estimate(read_cohort(json.loads(raw), args.cohort), args.trials, args.seed)
    result.update(cohort=args.cohort, input_sha256=hashlib.sha256(raw).hexdigest())
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()


"""Analyze completed R2/P6/P7 records without loading a policy or simulator."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from bootstrap_round2_building import estimate

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments/round2"
OUT = ROOT / "r2_followup_20261211"
ARMS = ("hot_loop_full", "elreyleon", "g_m1_r2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cohort(folder):
    arms = {}
    hashes = {}
    for arm in ARMS:
        records = {}
        for path in sorted((folder / arm).glob("*.json")):
            data = read(path)
            if data["status"] != "complete_verified":
                raise ValueError(f"Incomplete record {path}")
            key = data["case"]["building"], data["case"]["weather"]
            if key in records:
                raise ValueError(f"Duplicate case {path}")
            means = data["means"]
            if abs(means["loss"] - means["comfort"] - means["energy_carbon"]) > 1e-9:
                raise ValueError(f"Loss components do not sum in {path}")
            records[key] = data
            hashes[path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        arms[arm] = records
    keys = set(arms["elreyleon"])
    if len(keys) != 18 or any(set(records) != keys for records in arms.values()):
        raise ValueError(f"Expected 18 paired cases in {folder}")
    return arms, hashes


def summarize(arms, keys):
    rows = [
        (b, w, arms["g_m1_r2"][b, w]["means"]["loss"],
         arms["elreyleon"][b, w]["means"]["loss"])
        for b, w in sorted(keys)
    ]
    result = estimate(rows, 20000, 20261211)
    result["leave_one_building_out_pct"] = {
        building: 100 * (
            sum(c for b, _, c, _ in rows if b != building) /
            sum(r for b, _, _, r in rows if b != building) - 1)
        for building in sorted({b for b, _ in keys})
    }
    result["case_wins"] = sum(c < r for _, _, c, r in rows)
    base = sum(r for _, _, _, r in rows)
    result["component_change_percentage_points_of_reference_loss"] = {
        metric: 100 * sum(
            arms["g_m1_r2"][key]["means"][metric] - arms["elreyleon"][key]["means"][metric]
            for key in keys
        ) / base
        for metric in ("comfort", "energy_carbon")
    }
    return result


def compare_case(arms, key, reference, candidate):
    a, b = arms[reference][key], arms[candidate][key]
    base = a["means"]["loss"]
    return {
        "reference": reference,
        "candidate": candidate,
        "reference_means": a["means"],
        "candidate_means": b["means"],
        "loss_change_pct": 100 * (b["means"]["loss"] / base - 1),
        "component_delta_percentage_points_of_reference_loss": {
            metric: 100 * (b["means"][metric] - a["means"][metric]) / base
            for metric in ("comfort", "energy_carbon")
        },
        "candidate_guard_stats": b["guard_stats"],
    }


def main():
    result = {"cohorts": {}, "phoenix": {}, "source_sha256": {}}
    for label, folder in (
        ("p6", ROOT / "elreyleon_p6_20261208"),
        ("p7", ROOT / "elreyleon_r3_20261209/p7"),
    ):
        arms, hashes = load_cohort(folder)
        result["source_sha256"].update(hashes)
        keys = set(arms["elreyleon"])
        result["cohorts"][label] = {
            "all": summarize(arms, keys),
            "by_weather": {
                weather: summarize(arms, {key for key in keys if key[1] == weather})
                for weather in sorted({w for _, w in keys})
            },
        }
        if label != "p7":
            continue
        for building in ("building_2026120933", "building_2026120936"):
            key = building, "phoenix_6"
            path = folder / "g_m1_r3" / f"{building}__phoenix_6.json"
            r3 = read(path)
            assert r3["status"] == "complete_verified"
            assert abs(sum(r3["means"][m] for m in ("comfort", "energy_carbon")) - r3["means"]["loss"]) < 1e-9
            arms.setdefault("g_m1_r3", {})[key] = r3
            result["source_sha256"][path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            result["phoenix"][building] = [
                compare_case(arms, key, ref, cand)
                for ref, cand in (
                    ("hot_loop_full", "elreyleon"),
                    ("hot_loop_full", "g_m1_r2"),
                    ("elreyleon", "g_m1_r2"),
                    ("g_m1_r2", "g_m1_r3"),
                )
            ]

    result["limits"] = [
        "Six building clusters per cohort; percentile intervals are descriptive.",
        "Weather windows are fixed. Weather subgroups contain six pairs each.",
        "P6 and P7 use different weather designs and are reported separately.",
        "The saved P7 outputs contain episode means and guard counters only.",
        "Hourly, zone, energy-vs-carbon and device attribution require a parity-checked diagnostic replay.",
        "A bootstrap resample fraction is not a hypothesis-test p-value.",
        "All P7 cases are now exposed for future design.",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = ["R2 follow-up, 11 December 2026", ""]
    for label, cohort in result["cohorts"].items():
        for weather, item in [("all", cohort["all"]), *cohort["by_weather"].items()]:
            lo, hi = item["percentile_95_ci_pct"]
            lobo = item["leave_one_building_out_pct"].values()
            lines.append(
                f"{label} {weather}: R2 vs elreyleon {item['pooled_change_pct']:+.4f}%; "
                f"building-bootstrap 95% [{lo:+.4f}, {hi:+.4f}]%; "
                f"LOBO [{min(lobo):+.4f}, {max(lobo):+.4f}]%; "
                f"wins {item['case_wins']}/{item['pairs']}"
            )
    lines += ["", "Phoenix component differences, pp of each comparison's reference loss"]
    for building, comparisons in result["phoenix"].items():
        for item in comparisons:
            parts = item["component_delta_percentage_points_of_reference_loss"]
            lines.append(
                f"{building} {item['candidate']} vs {item['reference']}: "
                f"total {item['loss_change_pct']:+.4f}%; "
                f"comfort {parts['comfort']:+.4f} pp; energy+carbon {parts['energy_carbon']:+.4f} pp"
            )
    lines += ["", *result["limits"]]
    summary = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

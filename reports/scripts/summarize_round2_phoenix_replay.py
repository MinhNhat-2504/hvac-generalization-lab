"""Summarize verified Phoenix replay traces; optionally wait for the scheduler."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments/round2/r2_followup_20261211/replay"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize():
    summaries = list(OUT.glob("*/*/summary.json"))
    if len(summaries) != 8:
        raise ValueError("Expected eight completed replays")
    output = {"cases": [], "interpretation": [
        "Hourly losses are sums of score-weighted loss components.",
        "Zone degree-person-step gaps are a diagnostic proxy, not the simulator comfort loss.",
        "Timestamps use the simulator clock represented as UTC, without local-time conversion.",
        "Correlations with release and price caps do not establish causality.",
    ]}
    for path in sorted(summaries):
        receipt = read(path)
        assert receipt["status"] == "complete_verified"
        fields = read(path.parent / "fields.json")
        columns = fields["observation_field_names"]
        now_col = columns.index("comfort_mode_now")
        mapping = fields["device_to_zone"]
        policy_zones = fields["policy_zones"]
        hours = defaultdict(lambda: dict(steps=0, loss=0., comfort=0., energy=0., carbon=0., price_cap_steps=0))
        zones = defaultdict(lambda: dict(occupied_steps=0, hot_gap_person_steps=0., cold_gap_person_steps=0.,
                                        false_release_steps=0, false_release_gap_person_steps=0.))
        trace = path.parent / "trace.jsonl.gz"
        assert hashlib.sha256(trace.read_bytes()).hexdigest() == receipt["trace_sha256"]
        count = 0
        with gzip.open(trace, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                assert row["step"] == count
                count += 1
                now = row["observation"][now_col] > .5
                hour = datetime.fromtimestamp(row["epoch"], timezone.utc).hour
                item = hours[f"{hour:02d}/{'comfort' if now else 'idle'}"]
                item["steps"] += 1
                for key in ("loss", "comfort", "energy", "carbon"):
                    item[key] += row[key]
                scale = row["state"].get("price_scale", [])
                item["price_cap_steps"] += bool(scale and max(scale) >= 8 - 1e-9)
                released = row["state"].get("released", [])
                active_release = set()
                debug = row["state"].get("debug")
                for j, device in enumerate(policy_zones):
                    if j >= len(released) or not released[j] or not now:
                        continue
                    # Matches the saved main audit definition: flagged and widened target.
                    if debug is not None:
                        low, high = debug[1][j], debug[2][j]
                        z = row["zone_truth"][mapping[device]]
                        if low >= z["heat_setpoint"] and high <= z["cool_setpoint"]:
                            continue
                    active_release.add(mapping[device])
                for zone_id, truth in row["zone_truth"].items():
                    if not now or truth["people"] <= 0:
                        continue
                    z = zones[zone_id]
                    hot = max(0., truth["temperature"] - truth["cool_setpoint"])
                    cold = max(0., truth["heat_setpoint"] - truth["temperature"])
                    z["occupied_steps"] += 1
                    z["hot_gap_person_steps"] += hot * truth["people"]
                    z["cold_gap_person_steps"] += cold * truth["people"]
                    if zone_id in active_release:
                        z["false_release_steps"] += 1
                        z["false_release_gap_person_steps"] += (hot + cold) * truth["people"]
        assert count == 8640
        for key, expected in receipt["means"].items():
            actual = sum(h["energy"] + h["carbon"] if key == "energy_carbon" else h[key] for h in hours.values()) / count
            assert abs(actual - expected) <= 1e-9
        output["cases"].append(dict(case=receipt["case"], arm=receipt["arm"], means=receipt["means"],
                                    by_hour=dict(sorted(hours.items())),
                                    by_zone=dict(sorted(zones.items(), key=lambda x: -x[1]["hot_gap_person_steps"])),
                                    mean_parity=receipt["mean_difference"]))
    target = OUT / "trace_analysis.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(f"Analyzed {len(output['cases'])} parity-verified traces", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        while True:
            status = read(OUT / "status.json")
            if status["status"] == "failed":
                raise RuntimeError("Replay scheduler failed; analysis withheld")
            if status["status"] == "complete_verified":
                break
            time.sleep(30)
    summarize()

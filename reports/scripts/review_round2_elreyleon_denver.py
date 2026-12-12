"""Matched-clock Denver regression accounting from frozen episode receipts."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/round2"
TRANSFER = ROOT / "elreyleon_transfer_20261208"
BUILDING = "building_2026120550"
WEATHER = "denver_7"
KEY = f"bench__{BUILDING}__{WEATHER}__nb"
COMPONENTS = ("comfort", "energy", "carbon", "fan", "cooling", "pump",
              "boiler_gas", "boiler_electric", "fan_on", "pump_on")
DEVICES = COMPONENTS[3:8]


def load(path):
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert receipt["status"] == "complete_verified" and receipt["steps"] == 8640
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["trace_sha256"]
    with path.open(newline="") as handle:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    assert len(rows) == 8640
    return receipt, rows


def values(row):
    result = {k: row[k] for k in ("comfort", "energy", "carbon", "fan_on", "pump_on")}
    for k in DEVICES:
        result[k] = row[k + "_weighted_energy"] + row[k + "_weighted_carbon"]
    return result


def main():
    c, a = load(TRANSFER / "elreyleon/jobs" / (KEY + ".csv"))
    b, ref = load(ROOT / "hot_loop_transfer_20261207/hot_loop_full/jobs" / (KEY + ".csv"))
    assert c["task"] == b["task"]
    hours, days, windows = (defaultdict(list) for _ in range(3))
    totals = []
    arrival = None
    for i, (x, y) in enumerate(zip(a, ref)):
        assert (x["epoch"], x["hour"], x["occupancy"], x["step"]) == (
            y["epoch"], y["hour"], y["occupancy"], y["step"])
        assert x["epoch"] == a[0]["epoch"] + i * 300
        # Trace hours use the reward label, which is one step after the action.
        day = i // 288
        occupied = x["occupancy"] > 0
        if not occupied:
            arrival = None
            phase = "empty"
        else:
            if arrival is None:
                arrival = i
            phase = "first_2h" if i - arrival < 24 else ("2_to_6h" if i - arrival < 72 else "later")
        v, r = values(x), values(y)
        row = {k: v[k] - r[k] for k in COMPONENTS}
        row.update(loss=-x["reward"] + y["reward"], occupancy=x["occupancy"])
        totals.append(row)
        hours[int(x["hour"])].append(row)
        days[day].append(row)
        windows[phase].append(row)

    def summarize(group):
        return {"steps": len(group), **{k: sum(r[k] for r in group) for k in totals[0]}}

    table = [{"hour": h, **summarize(seq)} for h, seq in sorted(hours.items())]
    target = TRANSFER / "denver_0550_hourly.csv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    info = dict(building=BUILDING, weather=WEATHER, total=summarize(totals),
                candidate=c["means"], control=b["means"],
                by_hour=table, by_operating_window={k: summarize(v) for k, v in windows.items()},
                by_episode_day={k: summarize(v) for k, v in days.items()},
                trace_sha256={"candidate": c["trace_sha256"], "control": b["trace_sha256"]})
    (TRANSFER / "denver_0550_review.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["total"])
    print("Hour by comfort:", [(x["hour"], round(x["comfort"], 5), round(x["loss"], 5))
                              for x in sorted(table, key=lambda x: -x["comfort"])[:8]])
    print("By window:", info["by_operating_window"])
    print("Largest days:", [(k, round(v["comfort"], 5)) for k, v in
          sorted(info["by_episode_day"].items(), key=lambda kv: -kv[1]["comfort"])[:8]])


if __name__ == "__main__":
    main()

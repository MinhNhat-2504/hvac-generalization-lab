"""Paired arrival summaries from completed, verified Phoenix traces."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

OUT = Path(__file__).resolve().parents[2] / "experiments/round2/r2_followup_20261211/replay/arrival"


def avg(rows, key):
    return statistics.mean(r[key] for r in rows)


def main():
    results, hashes, lines = {}, {}, ["Phoenix arrival diagnosis", ""]
    for building in ("building_2026120933", "building_2026120936"):
        results[building] = {}
        lines.append(building)
        steps = None
        for arm in ("hot_loop_full", "elreyleon", "g_m1_r2", "g_m1_r3"):
            path = OUT / f"{building}__{arm}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            events = [e for e in data["arrivals"] if not e["initial_episode"]]
            current = [e["step"] for e in events]
            if steps is None:
                steps = current
            assert current == steps and len(events) == 20
            windows = {name: {k: avg([e[name] for e in events], k) for k in
                       ("daytime_hot_gap_k", "fan_command", "sat_command_k", "pressure_command_pa", "price_scale", "cap")}
                       for name in ("pre30", "first60", "first180")}
            by_zone = defaultdict(list)
            for row in data["selected_zone_timeline"]:
                day = datetime.fromtimestamp(row["epoch"], timezone.utc).date().isoformat()
                by_zone[row["zone"], day].append(row)
            zone_events = []
            for (zone, day), rows in sorted(by_zone.items()):
                first = next((i for i, row in enumerate(rows) if row["people"] > 0), None)
                if first is None or first < 6 or first + 12 > len(rows):
                    continue
                before, after = rows[max(0, first-6):first], rows[first:first+12]
                zone_events.append(dict(zone=zone, day=day, step=rows[first]["step"],
                                        pre30_gap_k=avg(before, "daytime_hot_gap_k"),
                                        first60_gap_k=avg(after, "daytime_hot_gap_k"),
                                        first60_pressure_pa=avg(after, "pressure_command_pa")))
            hour = data["occupied_by_hour"]["06"]
            false = sum(v["false_release"]*v["samples"] for v in data["occupied_by_hour"].values())
            results[building][arm] = dict(windows=windows, occupied_hour06=hour,
                                         false_release_steps=false, selected_zone_arrivals=zone_events)
            lines.append(f"  {arm}: pre30 gap {windows['pre30']['daytime_hot_gap_k']:.4f} K; first60 gap {windows['first60']['daytime_hot_gap_k']:.4f} K; hour06 cap {100*hour['cap']:.2f}%; false-release steps {false:.0f}")
            for zone in sorted({e["zone"] for e in zone_events}):
                es = [e for e in zone_events if e["zone"] == zone]
                lines.append(f"    {zone}: {len(es)} arrival days; pre30 gap {avg(es,'pre30_gap_k'):.4f} K; first60 gap {avg(es,'first60_gap_k'):.4f} K; pressure {avg(es,'first60_pressure_pa'):.1f} Pa")
        matched = [{(e["zone"], e["day"], e["step"]) for e in r["selected_zone_arrivals"]} for r in results[building].values()]
        assert all(events == matched[0] for events in matched)
        lines.append("")
    limits = [
        "Matched public building arrivals; twenty days per episode. Zones may have far fewer arrival days.",
        "Gaps are diagnostic proxies. Means over all rooms differ from means over occupied room-steps.",
        "Observations precede the action, while zone truth follows the simulator step.",
        "VAV flow observation exposes capacity. AHU SAT sensor exposes the prior setpoint.",
        "Action saturation does not establish physical equipment capacity.",
        "These exposed traces localize a mechanism hypothesis; causal improvement needs an intervention."
    ]
    (OUT/"findings.json").write_text(json.dumps(dict(results=results, source_sha256=hashes, limitations=limits),indent=2)+"\n",encoding="utf-8")
    rendered = "\n".join(lines+limits)+"\n"
    (OUT/"findings.txt").write_text(rendered,encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

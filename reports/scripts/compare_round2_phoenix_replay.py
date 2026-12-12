"""Compare completed Phoenix replay summaries without rerunning a simulator."""
import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2] / "experiments/round2/r2_followup_20261211/replay"
COMPARISONS = (
    ("hot_loop_full", "g_m1_r2"),
    ("elreyleon", "g_m1_r2"),
    ("g_m1_r2", "g_m1_r3"),
)


def compare():
    raw = json.loads((ROOT / "trace_analysis.json").read_text())
    cases = {(r["case"]["building"], r["arm"]): r for r in raw["cases"]}
    assert len(cases) == 8
    results = []
    lines = ["Phoenix replay paired comparisons", "",
             "Loss components are score-weighted. Positive changes increase loss.",
             "Zone gaps are degree-person-step proxies and cannot be added to score loss.", ""]
    for building in sorted({b for b, _ in cases}):
        for reference, candidate in COMPARISONS:
            base, new = cases[building, reference], cases[building, candidate]
            assert set(base["by_hour"]) == set(new["by_hour"])
            hours = []
            for hour in base["by_hour"]:
                a, b = base["by_hour"][hour], new["by_hour"][hour]
                assert a["steps"] == b["steps"]
                hours.append(dict(hour=hour, steps=a["steps"],
                                  **{k: b[k] - a[k] for k in ("loss", "comfort", "energy", "carbon")}))
            delta = new["means"]["loss"] - base["means"]["loss"]
            assert abs(sum(h["loss"] for h in hours) / 8640 - delta) < 1e-9
            zones = []
            all_zones = set(base["by_zone"]) | set(new["by_zone"])
            for zone in all_zones:
                a, b = base["by_zone"].get(zone, {}), new["by_zone"].get(zone, {})
                metrics = ("hot_gap_person_steps", "cold_gap_person_steps", "false_release_steps",
                           "false_release_gap_person_steps")
                zones.append(dict(zone=zone, **{k: b.get(k, 0) - a.get(k, 0) for k in metrics}))
            ordered = sorted(hours, key=lambda h: -h["comfort"])
            result = dict(building=building, reference=reference, candidate=candidate,
                          loss_change_pct=100 * delta / base["means"]["loss"],
                          by_hour=hours,
                          by_zone=sorted(zones, key=lambda z: -z["hot_gap_person_steps"]))
            results.append(result)
            lines += [
                f"{building}: {candidate} vs {reference}: {result['loss_change_pct']:+.4f}%",
                "Largest hourly comfort increases (summed across episode days):",
                *[f"  {h['hour']}: comfort {h['comfort']:+.6f}, energy {h['energy']:+.6f}, carbon {h['carbon']:+.6f}"
                  for h in ordered[:4]],
                "Largest zone hot-gap increases (proxy):",
                *[f"  {z['zone']}: {z['hot_gap_person_steps']:+.3f} K-person-steps, false-release delta {z['false_release_steps']:+d}"
                  for z in result["by_zone"][:4]], ""]
    (ROOT / "paired_comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (ROOT / "paired_comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} paired comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        while not (ROOT / "trace_analysis.json").exists():
            status = json.loads((ROOT / "status.json").read_text())
            if status["status"] == "failed":
                raise RuntimeError("Replay failed; withholding paired comparisons")
            error = ROOT / "analysis.err"
            if error.exists() and error.stat().st_size:
                raise RuntimeError("Trace analysis failed; see analysis.err")
            time.sleep(30)
    compare()

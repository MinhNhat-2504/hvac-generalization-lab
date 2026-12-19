"""Generate paper numbers from completed attribution and cold receipts; no rollouts."""
import json
from pathlib import Path

import run_round2_two_track as campaign
from lock_round2_two_track_inputs import ensure_inputs
from summarize_round2_two_track import collect, validate_means


def build():
    ensure_inputs()
    assert (campaign.OUT / "cold_cohort.json").is_file(), "A completed cold cohort is required"
    campaign.generate()  # Existing cohort: verifies its files, does not regenerate.
    report = collect()
    assert report["attribution"]["complete"]
    protocol_sha = campaign.replay.sha(campaign.OUT / "protocol.json")
    provenance = dict(report["provenance"])
    cold = []
    for case in campaign.replay.read(campaign.OUT / "cold_cohort.json")["cases"]:
        values = {}
        for arm in campaign.ARMS:
            path = campaign.OUT / "cold" / arm / campaign.key(case) / "summary.json"
            receipt = campaign.replay.read(path)
            assert receipt["protocol_sha256"] == protocol_sha
            assert receipt["status"] == "complete_verified" and receipt["steps"] == 8640
            assert receipt["case"] == case and receipt["arm"] == arm and receipt["stage"] == "cold"
            values[arm] = validate_means(receipt["means"])
            provenance[path.relative_to(campaign.REPO).as_posix()] = campaign.replay.sha(path)
        cold.append(dict(case=case, means=values))
    assert len(cold) == 6
    def delta(arm, reference, rows=cold):
        return 100 * (sum(r["means"][arm]["loss"] for r in rows) / sum(r["means"][reference]["loss"] for r in rows) - 1)
    def worst(arm, reference):
        return max(100 * (r["means"][arm]["loss"] / r["means"][reference]["loss"] - 1) for r in cold)
    original_deltas = [100 * (r["means"]["m1_r2"]["loss"] / r["means"]["elreyleon"]["loss"] - 1) for r in cold]
    costs = [x for x in original_deltas if x > 0]
    best = min(range(len(cold)), key=lambda i: original_deltas[i])
    without_best = cold[:best] + cold[best+1:]
    macros = dict(ColdGuardVsReference=delta("m1_r2", "hot_loop_full"),
                  ColdOriginalVsReference=delta("elreyleon", "hot_loop_full"),
                  ColdGuardVsOriginal=delta("m1_r2", "elreyleon"),
                  ColdGuardWorst=worst("m1_r2", "hot_loop_full"),
                  ColdOriginalWorst=worst("elreyleon", "hot_loop_full"),
                  ColdBestVsOriginal=min(original_deltas),
                  ColdCostMin=min(costs), ColdCostMax=max(costs),
                  ColdWithoutBest=delta("m1_r2", "elreyleon", without_best))
    attr = report["attribution"]["pooled"]
    for name, prefix in (("m1_alone", "PilotMone"), ("r2_alone", "PilotRtwo"), ("combined", "PilotCombined")):
        value = attr["comparisons"][name]
        macros[prefix + "Loss"] = value["loss_change_pct"]
        for component, suffix in (("comfort", "Comfort"), ("energy_carbon", "Energy")):
            macros[prefix + suffix] = value["component_delta_pp_of_original_loss"][component]
    macros["PilotRtwoIncrement"] = attr["comparisons"]["r2_added_to_m1"]["loss_change_pct"]
    macros["PilotInteraction"] = attr["interaction_pp_of_original_loss"]["loss"]
    paper = campaign.REPO / "reports/paper_round2_release_audit"
    text = "% Generated from verified completed receipts; values retain their sign.\n"
    text += "".join("\\newcommand{\\" + name + "}{" + f"{value:+.2f}" + "}\n" for name, value in macros.items())
    (paper / "followup_macros.tex").write_text(text, encoding="utf-8")
    campaign.replay.write(paper / "followup_evidence.json", dict(
        protocol_sha256=protocol_sha, source_sha256=campaign.replay.sha(Path(__file__)),
        raw_values=macros, cold_cases=cold, attribution=report["attribution"], provenance=provenance,
        scope="Attribution is an exposed diagnostic sample; cold checks new geometry at a known weather window."))
    print(json.dumps(macros, indent=2))


if __name__ == "__main__":
    build()

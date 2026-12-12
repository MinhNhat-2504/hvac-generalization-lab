"""Freeze simulator and existing scenario inputs before any new rollout."""
from pathlib import Path
import run_round2_two_track as campaign


def ensure_inputs():
    protocol = campaign.prepare()
    manifest = campaign.OUT / "input_integrity.json"
    if manifest.exists():
        frozen = campaign.replay.read(manifest)
        assert frozen["protocol_sha256"] == campaign.replay.sha(campaign.OUT / "protocol.json")
        for path, expected in frozen["files"].items():
            assert campaign.replay.sha(campaign.REPO / path) == expected, path
        return frozen
    assert not list(campaign.OUT.glob("*/*/*/summary.json")), "Cannot lock inputs after results exist"
    paths = set((campaign.SIM / "smart_buildings").rglob("*.py"))
    paths.update(p for p in (campaign.SIM / "smart_buildings/weather").rglob("*") if p.is_file())
    for row in protocol["attribution"] + protocol["benchmark"]:
        case = row["case"]
        folder = campaign.SIM / case["scenarios"] / case["building"] / case["weather"]
        assert (folder / "config.gin").is_file()
        paths.update(p for p in folder.rglob("*") if p.is_file())
        paths.add(campaign.SIM / "smart_buildings/buildings" / (case["building"] + ".yaml"))
    paths.update(Path(__file__).resolve().parent / name for name in (
        "launch_round2_two_track.py", "lock_round2_two_track_inputs.py"))
    frozen = dict(protocol_sha256=campaign.replay.sha(campaign.OUT / "protocol.json"),
                  files={p.relative_to(campaign.REPO).as_posix(): campaign.replay.sha(p) for p in sorted(paths)})
    campaign.replay.write(manifest, frozen)
    return frozen


if __name__ == "__main__":
    print("Verified pinned inputs:", len(ensure_inputs()["files"]))

"""Fixed 2x2 window ablation, reusing the locked off/both episode references."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import elreyleon_readiness_windows as windows
import run_round2_room_readiness as screen

REPO = screen.REPO
REPLAY = screen.replay
OUT = REPO / "experiments/round2/readiness_windows_20261211"
ARMS = windows.ARMS
BUILDINGS = screen.BUILDINGS


def lock():
    proto = REPLAY.verify()
    old = REPLAY.read(REPO / "experiments/round2/room_readiness_20261211/protocol.json")
    for name, digest in old["source_sha256"].items():
        assert REPLAY.sha(REPO / name) == digest, name
    sources = dict(old["source_sha256"])
    for path in (Path(__file__).resolve(), REPO / "reports/scripts/elreyleon_readiness_windows.py"):
        sources[path.relative_to(REPO).as_posix()] = REPLAY.sha(path)
    references = {}
    for b in BUILDINGS:
        paths = [REPLAY.P7 / "p7" / a / f"{b}__phoenix_6.json" for a in ("g_m1_r2", "hot_loop_full")]
        paths.append(REPO / "experiments/round2/room_readiness_20261211" / b / "summary.json")
        for path in paths:
            assert REPLAY.read(path)["status"] == "complete_verified"
            references[path.relative_to(REPO).as_posix()] = REPLAY.sha(path)
    expected = dict(
        source_sha256=sources, reference_sha256=references,
        original_screen_protocol_sha256=REPLAY.sha(REPO / "experiments/round2/room_readiness_20261211/protocol.json"),
        prior_design_sha256=REPLAY.sha(REPO / "experiments/round2/room_readiness_20261211/hourly_analysis/window_ablation_design.json"),
        cases=[dict(building=b, weather="phoenix_6") for b in BUILDINGS],
        arms=list(ARMS), margin_k=.15, window_hours=1., steps=8640, reset_seed=20261202,
        rules=dict(pooled_vs_r2_max_pct=-1.,case_vs_hot_loop_max_pct=3.),
        selection="Among arms passing both gates, choose lowest pooled loss; exact ties favor first_hour_only.",
        scope="Exposed two-case factorial ablation; no fresh confirmation or Kaggle qualification.",
        next_stage="A passing arm requires multi-climate regression then a new-building confirmation after source lock.",
        equivalence="Existing combined and off references remain frozen; both-window policy is the exact existing factory.",
        alignment="Runner uses unchanged pre-action public clock hour buckets.")
    path = OUT / "protocol.json"
    if path.exists():
        assert REPLAY.read(path) == expected, "Ablation protocol changed"
    else:
        REPLAY.write(path, expected)
    for arm in ARMS:
        arm_path = OUT / arm / "protocol.json"
        value = dict(arm=arm,campaign_protocol_sha256=REPLAY.sha(path))
        if arm_path.exists():
            assert REPLAY.read(arm_path) == value
        else:
            REPLAY.write(arm_path,value)
    return proto


def task(arm, building, steps):
    proto = lock()
    def factory(base, enabled=True):
        return windows.make(base, arm if enabled else "off")
    # Adapt the existing Windows episode loop in this isolated worker process.
    # No source file or frozen protocol is modified.
    screen.OUT = OUT / arm
    screen.readiness = SimpleNamespace(make=factory)
    screen.lock = lambda: proto
    screen.task(building,steps)
    path = OUT / arm / building / ("summary.json" if steps==8640 else f"smoke{steps}.json")
    result = REPLAY.read(path)
    stats = result["readiness_stats"]
    assert stats["steps"] > 0
    if arm == "prestart_only":
        assert stats["steps"] == stats["prestart_steps"]
    else:
        assert stats["prestart_steps"] == 0
    if steps==720:
        assert result["disabled_parity_steps"]==720


def review():
    cases, arms = {}, {}
    for b in BUILDINGS:
        r2 = REPLAY.read(REPLAY.P7 / "p7/g_m1_r2" / f"{b}__phoenix_6.json")
        hl = REPLAY.read(REPLAY.P7 / "p7/hot_loop_full" / f"{b}__phoenix_6.json")
        both = REPLAY.read(REPO / "experiments/round2/room_readiness_20261211" / b / "summary.json")
        cases[b] = dict(r2=r2["means"],hot_loop=hl["means"],both=both["means"])
    for arm in ARMS:
        rows = []
        for b in BUILDINGS:
            path = OUT / arm / b / "summary.json"
            if not path.exists():
                continue
            result = REPLAY.read(path)
            assert result["status"]=="complete_verified"
            assert result["protocol_sha256"]==REPLAY.sha(OUT / arm / "protocol.json")
            mean=result["means"]
            assert all(math.isfinite(v) for v in mean.values())
            rows.append(dict(building=b,means=mean,
                             vs_r2_pct=100*(mean["loss"]/cases[b]["r2"]["loss"]-1),
                             vs_hl_pct=100*(mean["loss"]/cases[b]["hot_loop"]["loss"]-1)))
        entry=dict(completed=len(rows),total=2,cases=rows)
        if len(rows)==2:
            pooled=100*(sum(r["means"]["loss"] for r in rows)/sum(cases[r["building"]]["r2"]["loss"] for r in rows)-1)
            entry.update(pooled_vs_r2_pct=pooled,passed=pooled<=-1 and all(r["vs_hl_pct"]<=3 for r in rows))
        arms[arm]=entry
    complete=all(r["completed"]==2 for r in arms.values())
    result=dict(complete=complete,arms=arms,selected=None)
    if complete:
        passing=[a for a in ARMS if arms[a]["passed"]]
        result["selected"]=min(passing,key=lambda a:arms[a]["pooled_vs_r2_pct"]) if passing else None
        interaction={}
        for b in BUILDINGS:
            a=REPLAY.read(OUT/"first_hour_only"/b/"summary.json")["means"]
            p=REPLAY.read(OUT/"prestart_only"/b/"summary.json")["means"]
            interaction[b]={k:cases[b]["both"][k]-a[k]-p[k]+cases[b]["r2"][k] for k in a}
        result["interaction_mean_loss_components"]=interaction
        lines=["Readiness window ablation vs frozen R2",""]
        for arm in ARMS:
            lines.append(f"{arm}: pooled {arms[arm]['pooled_vs_r2_pct']:+.4f}%, passed={arms[arm]['passed']}")
            lines += [f"  {r['building']}: R2 {r['vs_r2_pct']:+.4f}%, Hot Loop Full {r['vs_hl_pct']:+.4f}%" for r in arms[arm]["cases"]]
        lines.append(f"Selected exposed-screen arm: {result['selected']}; fresh confirmation still required.")
        (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    REPLAY.write(OUT/"review.json",result)
    return result


def run():
    import psutil
    lock()
    jobs=[(arm,BUILDINGS[0],720) for arm in ARMS]
    jobs += [(arm,b,8640) for arm in ARMS for b in BUILDINGS]
    for i,(arm,b,steps) in enumerate(jobs):
        while psutil.virtual_memory().available < 1.5*2**30:
            REPLAY.write(OUT/"status.json",dict(status="waiting_for_ram",job=i,total_jobs=6,arm=arm))
            time.sleep(30)
        REPLAY.write(OUT/"status.json",dict(status="running",stage="smoke" if steps==720 else "full",
                                          completed_full=max(0,i-2),total_full=4,job=i,total_jobs=6,
                                          arm=arm,building=b,steps=steps))
        with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
            child=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--task",arm,b,"--steps",str(steps)],
                                 cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        if child.returncode:
            REPLAY.write(OUT/"status.json",dict(status="failed",job=i,total_jobs=6,arm=arm,building=b))
            raise RuntimeError("Window ablation failed; see scheduler.log")
        if steps==8640:
            review()
    result=review()
    REPLAY.write(OUT/"status.json",dict(status="complete_verified",completed_full=4,total_full=4,selected=result["selected"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock",action="store_true")
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--task",nargs=2,metavar=("ARM","BUILDING"))
    mode.add_argument("--review",action="store_true")
    parser.add_argument("--steps",type=int,choices=(720,8640),default=8640)
    args=parser.parse_args()
    if args.lock:lock()
    elif args.run:run()
    elif args.review:lock();review()
    else:
        assert args.task[0] in ARMS and args.task[1] in BUILDINGS
        task(*args.task,args.steps)

"""Multi-climate regression of the frozen per-room timing candidate on a fixed ten-case plan."""
import argparse
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

import elreyleon_adaptive_readiness as candidate
import run_round2_adaptive_readiness as screen

REPO, SIM = screen.REPO, screen.SIM
REPLAY, BENCH = screen.replay, screen.benchmark
CAMPAIGN = REPO / "experiments/round2/adaptive_room_readiness_20261211"
OUT = CAMPAIGN / "regression"


def setup():
    proto = screen.lock()
    plan_path = CAMPAIGN / "regression_plan.json"
    plan = REPLAY.read(plan_path)
    assert REPLAY.sha(CAMPAIGN / "protocol.json") == plan["screen_protocol_sha256"]
    assert REPLAY.sha(screen.CANDIDATE) == plan["candidate_source_sha256"]
    review = REPLAY.read(CAMPAIGN / "review.json")
    assert review["completed"] == review["total"] == 2 and review["passed"]
    assert review["pooled_vs_r2_pct"] <= -1
    assert all(c["vs_hl_pct"] <= 3 for c in review["cases"])
    assert len(plan["cases"]) == 10
    for row in plan["cases"]:
        for arm in ("r2", "hot_loop"):
            path = REPO / row[arm + "_reference"]
            assert REPLAY.sha(path) == row[arm + "_sha256"]
            assert REPLAY.read(path)["status"] == "complete_verified"
        case = row["case"]
        assert (SIM / case["scenarios"] / case["building"] / case["weather"] / "config.gin").is_file()
    p6 = REPO / "experiments/round2/elreyleon_p6_20261208/cohort.json"
    for name, digest in REPLAY.read(p6)["files"].items():
        assert REPLAY.sha(SIM / name) == digest, name
    expected = dict(
        plan_sha256=REPLAY.sha(plan_path),screen_protocol_sha256=REPLAY.sha(CAMPAIGN / "protocol.json"),
        screen_review_sha256=REPLAY.sha(CAMPAIGN / "review.json"),
        p6_cohort_sha256=REPLAY.sha(p6),
        source_sha256={str(p.relative_to(REPO)).replace("\\","/"):REPLAY.sha(p)
                       for p in (Path(__file__).resolve(),screen.CANDIDATE,Path(screen.__file__).resolve())},
        steps=8640,reset_seed=20261202,rules=plan["gates"],
        scope="Ten-case exposed multi-climate regression. No candidate change or fresh-confirmation claim.")
    path = OUT / "protocol.json"
    if path.exists():
        assert REPLAY.read(path) == expected, "Regression protocol changed"
    else:
        REPLAY.write(path,expected)
    return proto, plan


def key(case):
    return case["building"] + "__" + case["weather"]


def task(index):
    proto,plan = setup()
    row=plan["cases"][index]
    case=row["case"]
    folder_out=OUT / "cases" / key(case)
    result_path=folder_out/"summary.json"
    if result_path.exists():
        receipt=REPLAY.read(result_path)
        assert receipt["status"]=="complete_verified"
        assert receipt["protocol_sha256"]==REPLAY.sha(OUT/"protocol.json")
        return
    BENCH.STUB=OUT/"stub"
    BENCH.ensure_stub()
    base=BENCH.load_notebook_policy(REPO/proto["elreyleon"]["path"])
    os.chdir(SIM)
    sys.path.insert(0,str(SIM))
    from numba import njit
    from smart_buildings import evaluate as ev

    @njit
    def seed(value):
        np.random.seed(value)

    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    folder=SIM/case["scenarios"]/case["building"]/case["weather"]
    env=ev.load_hybrid_environment(folder/"config.gin")
    spec=env.action_spec()
    policy=candidate.make(base)(ev.create_building_meta_data(env,folder),spec)
    obs,_=env.reset()
    totals=dict(loss=0.,comfort=0.,energy_carbon=0.)
    buckets={}
    start=time.monotonic()
    for i in range(8640):
        hour,_=policy._clock(np.asarray(obs))
        action=policy.get_action(obs)
        valid=ev.validate_action(action,spec)
        assert all(np.isfinite(v).all() for v in valid.values())
        assert all(np.array_equal(action[k],valid[k]) for k in action),"action clipped"
        obs,reward,done,truncated,_=env.step(valid)
        assert not done and not truncated
        _,response=env.get_reward_info_and_response()
        values=dict(loss=-float(reward),comfort=-.6*float(response.normalized_productivity_regret),
                    energy_carbon=.2*float(response.normalized_energy_cost+response.normalized_carbon_emission))
        bucket=buckets.setdefault(str(int(hour)),dict(steps=0,**{k:0. for k in totals}))
        bucket["steps"]+=1
        for k,v in values.items():totals[k]+=v;bucket[k]+=v
        if (i+1)%288==0:
            REPLAY.write(folder_out/"progress.json",dict(step=i+1,total=8640,seconds=time.monotonic()-start))
    assert abs(totals["loss"]-totals["comfort"]-totals["energy_carbon"])<1e-4
    assert getattr(policy,"controller_errors",0)==0 and policy.stats.get("guarded_steps",0)==0
    assert np.all(policy.room_lead_minutes>=candidate.MIN_LEAD_MINUTES)
    assert np.all(policy.room_lead_minutes<=candidate.MAX_LEAD_MINUTES)
    means={k:v/8640 for k,v in totals.items()}
    r2=REPLAY.read(REPO/row["r2_reference"])["means"]
    hl=REPLAY.read(REPO/row["hot_loop_reference"])["means"]
    REPLAY.write(result_path,dict(status="complete_verified",case=case,steps=8640,means=means,
                                 protocol_sha256=REPLAY.sha(OUT/"protocol.json"),
                                 guard_stats=policy.guard_stats,readiness_stats=policy.readiness_stats,
                                 room_lead_minutes=policy.room_lead_minutes.tolist(),
                                 seconds=time.monotonic()-start,by_hour=buckets,
                                 r2_means=r2,hot_loop_means=hl))
    print(index,key(case),means,flush=True)


def review():
    _,plan=setup()
    cases=[]
    for row in plan["cases"]:
        path=OUT/"cases"/key(row["case"])/"summary.json"
        if not path.exists():continue
        receipt=REPLAY.read(path)
        assert receipt["status"]=="complete_verified" and receipt["protocol_sha256"]==REPLAY.sha(OUT/"protocol.json")
        m,r,h=receipt["means"],receipt["r2_means"],receipt["hot_loop_means"]
        assert all(math.isfinite(v) for v in m.values())
        cases.append(dict(case=row["case"],means=m,r2_means=r,hot_loop_means=h,
                          vs_r2_pct=100*(m["loss"]/r["loss"]-1),
                          vs_hl_pct=100*(m["loss"]/h["loss"]-1)))
    output=dict(completed=len(cases),total=10,cases=cases)
    if len(cases)==10:
        pooled=100*(sum(r["means"]["loss"] for r in cases)/sum(r["r2_means"]["loss"] for r in cases)-1)
        worst=max(r["vs_hl_pct"] for r in cases)
        output.update(pooled_vs_r2_pct=pooled,worst_vs_hl_pct=worst,passed=pooled<=-1 and worst<=3)
        lines=[f"Ten-case regression: pooled vs R2 {pooled:+.4f}%, worst vs HL {worst:+.4f}%, passed={output['passed']}"]
        lines += [f"{key(r['case'])}: R2 {r['vs_r2_pct']:+.4f}%, HL {r['vs_hl_pct']:+.4f}%" for r in cases]
        (OUT/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    REPLAY.write(OUT/"review.json",output)
    return output


def run():
    import psutil
    _,plan=setup()
    for i,row in enumerate(plan["cases"]):
        while psutil.virtual_memory().available<1.5*2**30:
            REPLAY.write(OUT/"status.json",dict(status="waiting_for_ram",completed=i,total=10))
            time.sleep(30)
        REPLAY.write(OUT/"status.json",dict(status="running",completed=i,total=10,case=row["case"]))
        with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
            child=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--task",str(i)],
                                 cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        if child.returncode:
            REPLAY.write(OUT/"status.json",dict(status="failed",completed=i,total=10,case=row["case"]))
            raise RuntimeError("Regression worker failed")
        review()
    result=review()
    REPLAY.write(OUT/"status.json",dict(status="complete_verified",completed=10,total=10,passed=result["passed"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock",action="store_true")
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--task",type=int,choices=range(10))
    mode.add_argument("--review",action="store_true")
    args=parser.parse_args()
    if args.lock:setup()
    elif args.run:run()
    elif args.review:review()
    else:task(args.task)

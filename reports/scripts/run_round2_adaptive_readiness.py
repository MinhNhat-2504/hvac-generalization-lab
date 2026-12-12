"""Windows screen of per-room morning-feedback timing, using exposed Phoenix cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

import elreyleon_guards as guards
import elreyleon_adaptive_readiness as readiness
import replay_round2_phoenix_followup as replay
import run_public_benchmark as benchmark

REPO, SIM = replay.REPO, replay.SIM
OUT = REPO / "experiments/round2/adaptive_room_readiness_20261211"
CANDIDATE = REPO / "reports/scripts/elreyleon_adaptive_readiness.py"
BUILDINGS = ("building_2026120933", "building_2026120936")


def lock():
    proto = replay.verify()
    expected = dict(
        source_sha256={p.relative_to(REPO).as_posix():replay.sha(p) for p in
                       (Path(__file__).resolve(),CANDIDATE,REPO/"reports/scripts/elreyleon_guards.py",
                        REPO/"reports/scripts/replay_round2_phoenix_followup.py")},
        original_protocol_sha256=replay.sha(replay.P7/"protocol.json"),
        evidence_sha256=replay.sha(REPO/"experiments/round2/r2_followup_20261211/replay/arrival/findings.json"),
        buildings=list(BUILDINGS),weather="phoenix_6",steps=8640,reset_seed=20261202,
        parameters=dict(margin_k=readiness.READY_MARGIN_K,prestart_hours=readiness.PRESTART_HOURS,
                        occupied_hours=readiness.OCCUPIED_HOURS,
                        min_lead_minutes=readiness.MIN_LEAD_MINUTES,
                        max_lead_minutes=readiness.MAX_LEAD_MINUTES,
                        late_increment_minutes=readiness.LATE_INCREMENT_MINUTES,
                        early_decrement_minutes=readiness.EARLY_DECREMENT_MINUTES,
                        feedback_deadband_k=readiness.FEEDBACK_DEADBAND_K),
        rules=dict(pooled_vs_r2_max_pct=-1.0,case_vs_hot_loop_max_pct=3.0),
        scope="Exposed development screen. Passing is not fresh confirmation.",
        next_stage="If screen passes, evaluate regression cases before a new-building confirmation; lock that cohort before any candidate rollout there.",
        design="One fixed feedback design: room leads start at 60 min, adapt once per first occupied morning from public estimated temperature, bounded 30..120 min. No parameter search.",
        prior_screen_protocol_sha256=replay.sha(REPO/"experiments/round2/room_readiness_20261211/protocol.json"),
        rate_audit_sha256=replay.sha(REPO/"experiments/round2/adaptive_readiness_20261211/rate_audit.json"))
    path=OUT/"protocol.json"
    if path.exists():
        assert replay.read(path)==expected,"screen protocol changed"
    else:
        replay.write(path,expected)
    return proto


def task(building,steps):
    proto=lock()
    destination=OUT/building
    result=destination/("summary.json" if steps==8640 else f"smoke{steps}.json")
    if result.exists():
        assert replay.read(result)["protocol_sha256"]==replay.sha(OUT/"protocol.json")
        return
    benchmark.STUB=OUT/"stub";benchmark.ensure_stub()
    base=benchmark.load_notebook_policy(REPO/proto["elreyleon"]["path"])
    candidate=readiness.make(base)
    os.chdir(SIM);sys.path.insert(0,str(SIM))
    from numba import njit
    from smart_buildings import evaluate as ev

    @njit
    def seed(n):np.random.seed(n)

    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    reference=replay.read(replay.P7/"p7/g_m1_r2"/f"{building}__phoenix_6.json")
    folder=SIM/reference["case"]["scenarios"]/building/"phoenix_6"
    env=ev.load_hybrid_environment(folder/"config.gin")
    spec=env.action_spec();meta=ev.create_building_meta_data(env,folder)
    policy=candidate(meta,spec)
    original=guards.make(base,("M1","R2"))(meta,spec) if steps!=8640 else None
    disabled=readiness.make(base,enabled=False)(meta,spec) if steps!=8640 else None
    obs,_=env.reset()
    sums=dict(loss=0.,comfort=0.,energy_carbon=0.)
    by_hour={}
    start=time.monotonic()
    for i in range(steps):
        if original is not None:
            a,b=original.get_action(obs),disabled.get_action(obs)
            assert all(np.array_equal(a[k],b[k]) for k in a),"disabled action differs from R2"
        hour,day=policy._clock(np.asarray(obs))
        action=policy.get_action(obs)
        valid=ev.validate_action(action,spec)
        assert all(np.isfinite(v).all() for v in valid.values())
        assert all(np.array_equal(action[k],valid[k]) for k in action),"action clipped"
        obs,reward,done,truncated,_=env.step(valid)
        assert not done and not truncated
        _,response=env.get_reward_info_and_response()
        row=dict(loss=-float(reward),comfort=-.6*float(response.normalized_productivity_regret),
                 energy_carbon=.2*float(response.normalized_energy_cost+response.normalized_carbon_emission))
        bucket=by_hour.setdefault(str(int(hour)),dict(steps=0,**{k:0. for k in sums}))
        bucket["steps"]+=1
        for key,value in row.items():sums[key]+=value;bucket[key]+=value
        if (i+1)%288==0:
            replay.write(destination/"progress.json",dict(step=i+1,total=steps,seconds=time.monotonic()-start))
    assert abs(sums["loss"]-sums["comfort"]-sums["energy_carbon"])<1e-4
    assert getattr(policy,"controller_errors",0)==0
    assert policy.stats.get("guarded_steps",0)==0
    if steps==720:
        assert policy.readiness_stats["steps"]>0,"candidate never activated in smoke"
        assert policy.readiness_stats["feedback_days"]>0,"feedback never ran in smoke"
    means={k:v/steps for k,v in sums.items()}
    replay.write(result,dict(status="complete_verified" if steps==8640 else "smoke_complete",
                            protocol_sha256=replay.sha(OUT/"protocol.json"),
                            case=reference["case"],steps=steps,means=means,
                            room_lead_minutes=policy.room_lead_minutes.tolist(),
                            guard_stats=policy.guard_stats,readiness_stats=policy.readiness_stats,
                            disabled_parity_steps=steps if original is not None else 0,
                            seconds=time.monotonic()-start,by_hour=by_hour))
    print(building,steps,means,policy.readiness_stats,flush=True)


def review():
    rows=[]
    for b in BUILDINGS:
        p=OUT/b/"summary.json"
        if not p.exists():continue
        actual=replay.read(p)
        r2=replay.read(replay.P7/"p7/g_m1_r2"/f"{b}__phoenix_6.json")
        hl=replay.read(replay.P7/"p7/hot_loop_full"/f"{b}__phoenix_6.json")
        rows.append(dict(building=b,means=actual["means"],r2_means=r2["means"],hl_means=hl["means"],
                         vs_r2_pct=100*(actual["means"]["loss"]/r2["means"]["loss"]-1),
                         vs_hl_pct=100*(actual["means"]["loss"]/hl["means"]["loss"]-1)))
    output=dict(completed=len(rows),total=2,cases=rows)
    if len(rows)==2:
        pooled=100*(sum(r["means"]["loss"] for r in rows)/sum(r["r2_means"]["loss"] for r in rows)-1)
        output.update(pooled_vs_r2_pct=pooled,passed=pooled<=-1 and max(r["vs_hl_pct"] for r in rows)<=3)
    replay.write(OUT/"review.json",output)
    return output


def run():
    import psutil
    lock()
    for i,b in enumerate(BUILDINGS):
        while psutil.virtual_memory().available<1.5*2**30:
            replay.write(OUT/"status.json",dict(status="waiting_for_ram",completed=i,total=2))
            time.sleep(30)
        replay.write(OUT/"status.json",dict(status="running",completed=i,total=2,building=b))
        with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
            child=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--task",b],
                                 cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        if child.returncode:
            replay.write(OUT/"status.json",dict(status="failed",completed=i,total=2,building=b))
            raise RuntimeError("Screen worker failed")
        review()
    result=review()
    replay.write(OUT/"status.json",dict(status="complete_verified",completed=2,total=2,passed=result["passed"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock",action="store_true");mode.add_argument("--run",action="store_true")
    mode.add_argument("--task",choices=BUILDINGS)
    parser.add_argument("--steps",type=int,choices=(720,8640),default=8640)
    args=parser.parse_args()
    if args.lock:lock()
    elif args.run:run()
    else:task(args.task,args.steps)

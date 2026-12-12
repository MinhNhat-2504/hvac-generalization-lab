"""Locked sequential paper attribution, public benchmark, and fresh cold-cohort campaign."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import replay_round2_phoenix_followup as replay
import run_public_benchmark as bench
import elreyleon_guards as guards

REPO,SIM=replay.REPO,replay.SIM
OUT=REPO/"experiments/round2/two_track_20261212"
RESEARCH=REPO/"experiments/round2/public_research_20261212"
COLD_SCENARIOS=Path("smart_buildings/holdout_cold_20261212")
SEED_START,SEED_ATTEMPTS,COLD_COUNT=2026121200,40,6
ARMS=("elreyleon","m1_r2","hot_loop_full")
SOURCE_FILES=("reports/scripts/run_round2_two_track.py","reports/scripts/public_notebook_adapters_20261212.py",
              "reports/scripts/elreyleon_guards.py","reports/scripts/replay_round2_phoenix_followup.py",
              "reports/scripts/run_public_benchmark.py","hvaclab/holdout.py")


def ref(path):
    return dict(path=path.relative_to(REPO).as_posix(),sha256=replay.sha(path))


def key(case):
    return case["building"]+"__"+case["weather"]


def prepare():
    original=replay.verify()
    selected=replay.read(RESEARCH/"selection.json")
    for model in selected.values():
        assert replay.sha(REPO/model["path"])==model["sha256"]
    p7=replay.P7/"p7"
    diagnostic_pairs=[
        ("building_2026120933","phoenix_6"),("building_2026120936","phoenix_6"),
        ("building_2026120936","singapore_3"),("building_2026120937","phoenix_6"),
        ("building_2026120932","phoenix_6"),("building_2026120935","singapore_3")]
    attribution=[]
    for b,w in diagnostic_pairs:
        original_path=p7/"elreyleon"/f"{b}__{w}.json"
        attribution.append(dict(case=replay.read(original_path)["case"],
                                references=dict(elreyleon=ref(original_path),
                                                m1_r2=ref(p7/"g_m1_r2"/original_path.name))))
    regression=replay.read(REPO/"experiments/round2/adaptive_room_readiness_20261211/regression_plan.json")
    benchmark=[]
    for row in regression["cases"]:
        case=row["case"]
        if case["weather"].startswith("minneapolis"):continue
        r2=REPO/row["r2_reference"]
        baseline=r2.parent.parent/"elreyleon"/r2.name
        benchmark.append(dict(case=case,references=dict(elreyleon=ref(baseline),m1_r2=ref(r2))))
    gate=replay.read(REPO/"experiments/round2/public_rescan_20261208/plan.json")
    for case in gate["cases"]:
        if not case["weather"].startswith("fairbanks"):continue
        baseline=REPO/"experiments/round2/public_rescan_20261208/elreyleon/jobs"/("bench__"+key(case)+"__nb.json")
        benchmark.append(dict(case=case,references=dict(elreyleon=ref(baseline),m1_r2=None)))
    assert len(benchmark)==10
    weather=SIM/"smart_buildings/weather/fairbanks_3.yaml"
    expected=dict(
        sources={p:replay.sha(REPO/p) for p in SOURCE_FILES},
        original_protocol_sha256=replay.sha(replay.P7/"protocol.json"),
        selection_sha256=replay.sha(RESEARCH/"selection.json"),models=selected,
        frozen_models={k:original[k] for k in ("elreyleon","hot_loop_full")},
        attribution=attribution,benchmark=benchmark,
        cold=dict(seed_start=SEED_START,max_attempts=SEED_ATTEMPTS,count=COLD_COUNT,
                  scenarios=COLD_SCENARIOS.as_posix(),weather=["fairbanks_3"],weather_sha256=replay.sha(weather),
                  scope="Fresh generated geometry at a public known weather window; no unseen-weather claim."),
        steps=8640,seed=20261202,
        attribution_rule="Purposefully sampled diagnostic cases; report all arms, no selection claim.",
        benchmark_rule="Pooled <= -1% vs M1+R2 and every case <= +3% vs M1+R2; expose elreyleon comparisons too.",
        runtime_rule="No new controller improvement before its mechanism is supported by benchmark results.",
        cold_rule="Confirm existing M1+R2 vs Hot Loop Full (-1% pooled, +3% each), report comparison vs unchanged elreyleon.",
        memory_gate_gib=1.5,workers=1)
    path=OUT/"protocol.json"
    if path.exists():
        assert replay.read(path)==expected,"campaign inputs changed"
    else:
        target=(SIM/COLD_SCENARIOS).resolve()
        assert target.is_relative_to(SIM.resolve()) and not target.exists()
        for seed in range(SEED_START,SEED_START+SEED_ATTEMPTS):
            assert not (SIM/f"smart_buildings/buildings/building_{seed}.yaml").exists(),"cold seed already exists"
        replay.write(path,expected)
    return expected


def ensure_ram(stage):
    import psutil
    while psutil.virtual_memory().available<1.5*2**30:
        replay.write(OUT/"status.json",dict(status="waiting_for_ram",stage=stage,
                                          available_gib=psutil.virtual_memory().available/2**30))
        time.sleep(30)


def generate():
    protocol=prepare()
    receipt=OUT/"cold_cohort.json"
    if receipt.exists():
        cohort=replay.read(receipt)
        assert cohort["protocol_sha256"]==replay.sha(OUT/"protocol.json")
        for p,h in cohort["files"].items():assert replay.sha(SIM/p)==h,p
        return cohort["cases"]
    target=(SIM/COLD_SCENARIOS).resolve()
    assert target.is_relative_to(SIM.resolve())
    replay.write(OUT/"cold_generation_started.json",dict(target=str(target),protocol_sha256=replay.sha(OUT/"protocol.json")))
    os.chdir(SIM);sys.path.insert(0,str(SIM))
    spec=importlib.util.spec_from_file_location("cold_holdout",REPO/"hvaclab/holdout.py")
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    buildings=helper.build_valid_set(SEED_START,COLD_COUNT,["fairbanks_3"],COLD_SCENARIOS,max_attempts=SEED_ATTEMPTS)
    assert len(buildings)==COLD_COUNT
    paths=[p for p in target.rglob("*") if p.is_file()]
    paths += [SIM/"smart_buildings/buildings"/(b+".yaml") for b in buildings]
    cases=[dict(building=b,weather="fairbanks_3",scenarios=COLD_SCENARIOS.as_posix()) for b in buildings]
    replay.write(receipt,dict(protocol_sha256=replay.sha(OUT/"protocol.json"),cases=cases,
                             files={p.relative_to(SIM).as_posix():replay.sha(p) for p in paths}))
    print("Cold cohort generated",buildings,flush=True)
    return cases


def load_policy(arm,protocol):
    bench.STUB=OUT/"stub";bench.ensure_stub()
    if arm=="avikdas567":
        if str(bench.STUB) not in sys.path:sys.path.insert(0,str(bench.STUB))
        from kaggle_evaluation.smart_buildings_inference_server import Policy
        from public_notebook_adapters_20261212 import load_avik_rerun
        return load_avik_rerun(REPO/protocol["models"][arm]["path"],Policy)
    if arm=="nmindui":
        return bench.load_notebook_policy(REPO/protocol["models"][arm]["path"])
    model=protocol["frozen_models"]["hot_loop_full" if arm=="hot_loop_full" else "elreyleon"]
    cls=bench.load_notebook_policy(REPO/model["path"])
    parts={"m1":("M1",),"r2":("R2",),"m1_r2":("M1","R2")}
    return guards.make(cls,parts[arm]) if arm in parts else cls


def task(stage,arm,index,steps):
    import numpy as np
    from numba import njit
    protocol=prepare()
    rows=protocol[stage] if stage in ("attribution","benchmark") else [dict(case=c) for c in generate()]
    case=rows[index]["case"]
    destination=OUT/stage/arm/key(case)
    path=destination/("summary.json" if steps==8640 else f"smoke{steps}.json")
    if path.exists():
        result=replay.read(path)
        assert result["status"]=="complete_verified" and result["protocol_sha256"]==replay.sha(OUT/"protocol.json")
        return
    cls=load_policy(arm,protocol)
    os.chdir(SIM);sys.path.insert(0,str(SIM))
    from smart_buildings import evaluate as ev

    @njit
    def seed(n):np.random.seed(n)

    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    folder=SIM/case["scenarios"]/case["building"]/case["weather"]
    env=ev.load_hybrid_environment(folder/"config.gin")
    action_spec=env.action_spec()
    policy=cls(ev.create_building_meta_data(env,folder),action_spec)
    obs,_=env.reset()
    sums=dict(loss=0.,comfort=0.,energy_carbon=0.)
    start=time.monotonic()
    for i in range(steps):
        action=policy.get_action(obs)
        valid=ev.validate_action(action,action_spec)
        assert all(np.isfinite(v).all() for v in valid.values())
        assert all(np.array_equal(action[k],valid[k]) for k in action),"action clipped"
        obs,reward,done,truncated,_=env.step(valid)
        assert not done and not truncated
        _,response=env.get_reward_info_and_response()
        sums["loss"]-=float(reward)
        sums["comfort"]-=.6*float(response.normalized_productivity_regret)
        sums["energy_carbon"]+=.2*float(response.normalized_energy_cost+response.normalized_carbon_emission)
        if (i+1)%288==0:
            replay.write(destination/"progress.json",dict(step=i+1,total=steps,seconds=time.monotonic()-start))
    assert abs(sums["loss"]-sums["comfort"]-sums["energy_carbon"])<1e-4
    assert int(getattr(policy,"controller_errors",0))==0
    assert int(getattr(policy,"stats",{}).get("guarded_steps",0))==0
    replay.write(path,dict(status="complete_verified",stage=stage,arm=arm,case=case,steps=steps,
                           protocol_sha256=replay.sha(OUT/"protocol.json"),means={k:v/steps for k,v in sums.items()},
                           guard_stats=dict(getattr(policy,"guard_stats",{})),seconds=time.monotonic()-start))
    print(stage,arm,key(case),steps,"complete",flush=True)


def cached(reference):
    path=REPO/reference["path"]
    assert replay.sha(path)==reference["sha256"]
    value=replay.read(path);assert value["status"]=="complete_verified"
    return value["means"]


def result(stage,arm,case):
    path=OUT/stage/arm/key(case)/"summary.json"
    if not path.exists():return None
    value=replay.read(path)
    assert value["status"]=="complete_verified" and value["steps"]==8640
    assert value["protocol_sha256"]==replay.sha(OUT/"protocol.json")
    return value["means"]


def review():
    protocol=prepare()
    report=dict(attribution=[],benchmark={},cold=[])
    for row in protocol["attribution"]:
        base={a:cached(r) for a,r in row["references"].items()}
        base.update({a:result("attribution",a,row["case"]) for a in ("m1","r2")})
        if all(v is not None for v in base.values()):
            report["attribution"].append(dict(case=row["case"],means=base,
                interaction=base["m1_r2"]["loss"]-base["m1"]["loss"]-base["r2"]["loss"]+base["elreyleon"]["loss"]))
    for arm in protocol["models"]:
        rows=[]
        for row in protocol["benchmark"]:
            new=result("benchmark",arm,row["case"])
            r2=cached(row["references"]["m1_r2"]) if row["references"]["m1_r2"] else result("benchmark","m1_r2",row["case"])
            if new is None or r2 is None:continue
            base=cached(row["references"]["elreyleon"])
            rows.append(dict(case=row["case"],means=new,r2=r2,elreyleon=base,
                             vs_r2_pct=100*(new["loss"]/r2["loss"]-1)))
        item=dict(completed=len(rows),total=10,cases=rows)
        if len(rows)==10:
            pooled=100*(sum(x["means"]["loss"] for x in rows)/sum(x["r2"]["loss"] for x in rows)-1)
            worst=max(x["vs_r2_pct"] for x in rows)
            item.update(pooled_vs_r2_pct=pooled,worst_vs_r2_pct=worst,passed=pooled<=-1 and worst<=3)
        report["benchmark"][arm]=item
    receipt=OUT/"cold_cohort.json"
    if receipt.exists():
        for case in replay.read(receipt)["cases"]:
            values={arm:result("cold",arm,case) for arm in ARMS}
            if all(v is not None for v in values.values()):
                report["cold"].append(dict(case=case,means=values,
                    vs_hot_loop_pct=100*(values["m1_r2"]["loss"]/values["hot_loop_full"]["loss"]-1),
                    vs_elreyleon_pct=100*(values["m1_r2"]["loss"]/values["elreyleon"]["loss"]-1)))
    replay.write(OUT/"review.json",report)
    return report


def run():
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    protocol=prepare()
    jobs=[("benchmark",a,0,144) for a in protocol["models"]]
    jobs += [("attribution",a,i,8640) for i in range(6) for a in ("m1","r2")]
    jobs += [("benchmark","m1_r2",i,8640) for i,r in enumerate(protocol["benchmark"]) if r["references"]["m1_r2"] is None]
    jobs += [("benchmark",a,i,8640) for a in protocol["models"] for i in range(10)]
    failed=set()
    completed=0
    for stage,arm,index,steps in jobs:
        if stage=="benchmark" and arm in failed:continue
        ensure_ram(stage)
        replay.write(OUT/"status.json",dict(status="running",stage=stage,arm=arm,index=index,steps=steps,completed_jobs=completed))
        with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
            p=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--task",stage,arm,str(index),"--steps",str(steps)],
                             cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            if stage=="benchmark" and arm in protocol["models"]:
                failed.add(arm)
                replay.write(OUT/(arm+"_failure.json"),dict(stage=stage,index=index,steps=steps,exit_code=p.returncode))
                continue
            replay.write(OUT/"status.json",dict(status="failed",stage=stage,arm=arm,index=index))
            raise RuntimeError("Frozen-controller job failed")
        completed+=1
        if steps==8640:review()
    ensure_ram("cold_generation")
    with (OUT/"generation.log").open("a",encoding="utf-8") as log:
        p=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--generate"],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        replay.write(OUT/"status.json",dict(status="failed",stage="cold_generation"))
        raise RuntimeError("Cold cohort generation failed")
    cases=replay.read(OUT/"cold_cohort.json")["cases"]
    for i,case in enumerate(cases):
        for arm in ARMS:
            ensure_ram("cold")
            replay.write(OUT/"status.json",dict(status="running",stage="cold",arm=arm,index=i,case=case,completed_jobs=completed))
            with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
                p=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--task","cold",arm,str(i)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            if p.returncode:
                replay.write(OUT/"status.json",dict(status="failed",stage="cold",arm=arm,index=i))
                raise RuntimeError("Cold worker failed")
            completed+=1;review()
    report=review()
    replay.write(OUT/"status.json",dict(status="complete_with_exclusions" if failed else "complete_verified",
        completed_jobs=completed,excluded_models=sorted(failed),attribution_cases=len(report["attribution"]),cold_cases=len(report["cold"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock",action="store_true");group.add_argument("--run",action="store_true")
    group.add_argument("--task",nargs=3);group.add_argument("--generate",action="store_true")
    group.add_argument("--review",action="store_true")
    parser.add_argument("--steps",type=int,choices=(144,8640),default=8640)
    args=parser.parse_args()
    if args.lock:prepare()
    elif args.run:run()
    elif args.generate:generate()
    elif args.review:review()
    else:task(args.task[0],args.task[1],int(args.task[2]),args.steps)

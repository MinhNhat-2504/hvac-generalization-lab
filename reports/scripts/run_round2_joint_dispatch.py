"""One locked tiered joint-dispatch hypothesis: smoke -> screen -> regression -> fresh.

One Windows worker, automatic RAM wait and resume. No upload or submission.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import replay_round2_phoenix_followup as io
import run_round2_two_track as previous
import run_public_benchmark as bench
import elreyleon_guards as guards
import elreyleon_joint_dispatch as candidate

ROOT, SIM = io.REPO, io.SIM
OUT = ROOT / "experiments/round2/joint_dispatch_20261213"
SCRIPT = Path(__file__).resolve()
SCENARIOS = Path("smart_buildings/holdout_joint_dispatch_20261213")
FRESH_SEED, FRESH_COUNT, ATTEMPTS = 2026121700, 4, 80
WEATHERS = ("phoenix_6", "singapore_3", "fairbanks_3")
SOURCES = ("run_round2_joint_dispatch.py", "launch_round2_joint_dispatch.py", "elreyleon_joint_dispatch.py",
           "elreyleon_guards.py", "run_public_benchmark.py", "replay_round2_phoenix_followup.py", "run_round2_two_track.py")


def ref(path):
    assert path.exists(), path
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=io.sha(path))


def canonical(case):
    return {k: case[k] for k in ("building", "weather", "scenarios")}


def cached(reference):
    path=ROOT/reference["path"];assert io.sha(path)==reference["sha256"]
    value=io.read(path);assert value["status"]=="complete_verified"
    # Older P6/P7 receipts omit steps; their frozen protocols specify 8640.
    if "steps" in value:assert value["steps"]==8640
    return value["means"]


def prepare():
    old=previous.prepare()
    screen=[]
    for b,w in (("building_2026120936","phoenix_6"),("building_2026120936","singapore_3"),("building_2026120932","phoenix_6")):
        path=io.P7/"p7/g_m1_r2"/(b+"__"+w+".json")
        screen.append(dict(case=canonical(io.read(path)["case"]),r2=ref(path),hot_loop=ref(io.P7/"p7/hot_loop_full"/path.name)))
    denver=ROOT/"experiments/round2/elreyleon_guards_20261208/g_m1_r2/transfer27__building_2026120550__denver_7.json"
    screen.append(dict(case=canonical(io.read(denver)["case"]),r2=ref(denver),hot_loop=ref(ROOT/"experiments/round2/hot_loop_transfer_20261207/hot_loop_full/jobs/bench__building_2026120550__denver_7__nb.json")))
    regression=[]
    for row in old["benchmark"]:
        case=row["case"];r2=row["references"]["m1_r2"]
        if r2 is None:r2=ref(previous.OUT/"benchmark/m1_r2"/previous.key(case)/"summary.json")
        if case["weather"].startswith("fairbanks"):
            hot=ROOT/"experiments/round2/public_benchmark_20261206/hot_loop_full/jobs"/("bench__"+previous.key(case)+"__nb.json")
        else:
            r2path=ROOT/r2["path"];hot=r2path.parent.parent/"hot_loop_full"/r2path.name
        regression.append(dict(case=case,r2=r2,hot_loop=ref(hot)))
    assert len(screen)==4 and len(regression)==10
    old_meter=ROOT/"experiments/round2/zone_price_20261213"
    for item in screen:
        path=old_meter/"screen/m1_r2"/previous.key(item["case"])/"summary.json"
        item["metered_r2"]=ref(path)
        assert cached(item["metered_r2"])==cached(item["r2"])

    diagnostic_case=screen[0]["case"]
    original=old_meter/"diagnostics/elreyleon"/previous.key(diagnostic_case)/"summary.json"
    m1=old_meter/"diagnostics/m1"/previous.key(diagnostic_case)/"summary.json"
    diagnostics=[dict(case=diagnostic_case,arm="elreyleon",reference=ref(original)),dict(case=diagnostic_case,arm="m1",reference=ref(m1))]
    sources={"reports/scripts/"+s:io.sha(ROOT/"reports/scripts"/s) for s in SOURCES}
    sources["hvaclab/holdout.py"]=io.sha(ROOT/"hvaclab/holdout.py")
    path=OUT/"protocol.json"
    if path.exists():
        p=io.read(path)
        assert p["sources"]==sources and p["screen"]==screen and p["regression"]==regression and p["diagnostics"]==diagnostics
        for name,h in p["inputs"].items():assert io.sha(ROOT/name)==h,name
        return p
    target=(SIM/SCENARIOS).resolve();assert target.is_relative_to(SIM.resolve()) and not target.exists()
    assert all(not (SIM/f"smart_buildings/buildings/building_{s}.yaml").exists() for s in range(FRESH_SEED,FRESH_SEED+ATTEMPTS))
    paths=set((SIM/"smart_buildings").rglob("*.py"))
    paths.update(p for p in (SIM/"smart_buildings/weather").rglob("*") if p.is_file())
    for row in screen+regression:
        case=row["case"];folder=SIM/case["scenarios"]/case["building"]/case["weather"]
        paths.update(p for p in folder.rglob("*") if p.is_file())
        paths.add(SIM/"smart_buildings/buildings"/(case["building"]+".yaml"))
        cached(row["r2"]);cached(row["hot_loop"])
    p=dict(sources=sources,inputs={x.relative_to(ROOT).as_posix():io.sha(x) for x in sorted(paths)},
           model=old["frozen_models"]["elreyleon"],hot_loop_model=old["frozen_models"]["hot_loop_full"],
           screen=screen,regression=regression,diagnostics=diagnostics,
           hypothesis="Joint SAT/airflow dispatch: base price for adaptive reserve miss, M1 extra price only for true comfort miss; compare reserve and hard-band airflow catalogs. Keep original grids, M1 update and R2.",
           rejected_alternative="Zone-local pricing (+0.00792%) and pressure refinement (-0.29502%) fail the 1% screen gate; SAT-only densification rejected from saturated command audit.",
           analysis_sha256=io.sha(ROOT/"experiments/round2/joint_dispatch_20261213/analysis/mechanism.json"),
           fresh=dict(seed_start=FRESH_SEED,count=FRESH_COUNT,max_attempts=ATTEMPTS,weathers=WEATHERS,scenarios=SCENARIOS.as_posix()),
           gate=dict(pooled_vs_r2_max_pct=-1.,each_vs_r2_max_pct=3.,each_vs_hot_loop_max_pct=3.),
           promotion="No automatic deployment. Fresh evidence is 4 new geometries x 3 known weather windows; no unseen-weather claim.",
           steps=8640,reset_seed=20261202,workers=1,memory_gate_gib=1.5,
           budget=dict(screen_candidate=4,conditional_reprice_only_ablation=4,reused_screen_baselines=4,reused_diagnostic_episodes=2,regression_candidate=10,fresh_three_arms=36,total_full_max=54,smoke_steps=720))
    io.write(path,p);return p


def generate():
    p=prepare();receipt=OUT/"fresh_cohort.json"
    if receipt.exists():
        data=io.read(receipt);assert data["protocol_sha256"]==io.sha(OUT/"protocol.json")
        for name,h in data["files"].items():assert io.sha(SIM/name)==h,name
        return data["cases"]
    os.chdir(SIM);sys.path.insert(0,str(SIM))
    spec=importlib.util.spec_from_file_location("zone_fresh",ROOT/"hvaclab/holdout.py")
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    target=(SIM/SCENARIOS).resolve();assert target.is_relative_to(SIM.resolve())
    buildings=helper.build_valid_set(FRESH_SEED,FRESH_COUNT,list(WEATHERS),SCENARIOS,max_attempts=ATTEMPTS)
    assert len(buildings)==FRESH_COUNT
    files=[f for f in target.rglob("*") if f.is_file()]+[SIM/"smart_buildings/buildings"/(b+".yaml") for b in buildings]
    cases=[dict(building=b,weather=w,scenarios=SCENARIOS.as_posix()) for b in buildings for w in WEATHERS]
    io.write(receipt,dict(protocol_sha256=io.sha(OUT/"protocol.json"),cases=cases,files={f.relative_to(SIM).as_posix():io.sha(f) for f in files}))
    return cases


def folder(stage,arm,case):return OUT/stage/arm/previous.key(case)


def result(stage,arm,case):
    path=folder(stage,arm,case)/"summary.json"
    if not path.exists():
        if stage=="screen" and arm=="m1_r2":
            reference=next(row["metered_r2"] for row in prepare()["screen"] if row["case"]==case)
        elif stage=="diagnostics" and arm in ("elreyleon","m1"):
            reference=next(row["reference"] for row in prepare()["diagnostics"] if row["arm"]==arm and row["case"]==case)
        else:return None
        legacy=ROOT/reference["path"];assert io.sha(legacy)==reference["sha256"]
        receipt=io.read(legacy);assert receipt["status"]=="complete_verified" and receipt["steps"]==8640
        assert receipt["case"]==case and receipt["arm"]==arm
        return receipt
    r=io.read(path);assert r["status"]=="complete_verified" and r["protocol_sha256"]==io.sha(OUT/"protocol.json") and r["steps"]==8640
    return r


def task(stage,arm,index,steps):
    import numpy as np
    from numba import njit
    p=prepare()
    rows=p[stage] if stage in ("screen","regression","diagnostics") else [dict(case=c) for c in generate()]
    row=rows[index];case=row["case"];dest=folder(stage,arm,case)
    output=dest/("summary.json" if steps==8640 else "smoke.json")
    if output.exists():
        old=io.read(output);assert old["status"]=="complete_verified" and old["protocol_sha256"]==io.sha(OUT/"protocol.json");return
    bench.STUB=OUT/"stub";bench.ensure_stub()
    model=p["hot_loop_model"] if arm=="hot_loop_full" else p["model"]
    assert io.sha(ROOT/model["path"])==model["sha256"]
    base=bench.load_notebook_policy(ROOT/model["path"])
    parent=guards.make(base,("M1","R2"))
    if arm in ("candidate","disabled","ablation"):cls=candidate.make(base,ROOT/model["path"],enabled=arm!="disabled",hard_catalog=arm!="ablation")
    elif arm=="m1_r2":cls=parent
    elif arm=="m1":cls=guards.make(base,("M1",))
    else:cls=base
    os.chdir(SIM);sys.path.insert(0,str(SIM))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils import conversion_utils as conv
    @njit
    def seed(n):np.random.seed(n)
    random.seed(20261202);np.random.seed(20261202);seed(20261202)
    data=SIM/case["scenarios"]/case["building"]/case["weather"]
    env=ev.load_hybrid_environment(data/"config.gin");spec=env.action_spec();meta=ev.create_building_meta_data(env,data)
    policy=cls(meta,spec);shadow=parent(meta,spec) if arm=="disabled" else None
    obs,_=env.reset();io.write(dest/"progress.json",dict(step=0,total=steps,seconds=0.));sums=dict(loss=0.,comfort=0.,energy_carbon=0.)
    by_hour={};power_sums={k:0. for k in ("fan","cooling","pump","boiler_gas","boiler_electric")}
    energy_costs=dict.fromkeys(power_sums,0.);emissions=dict.fromkeys(power_sums,0.)
    count_idx=meta["observation_field_names"].index("num_occupants")
    start=time.monotonic()
    for i in range(steps):
        action=policy.get_action(obs)
        if shadow:
            expected=shadow.get_action(obs);assert all(np.array_equal(action[k],expected[k]) for k in action),"disabled action parity"
        valid=ev.validate_action(action,spec)
        assert all(np.isfinite(v).all() for v in valid.values()) and all(np.array_equal(action[k],valid[k]) for k in action)
        occupied=bool(obs[count_idx]>0)
        obs,reward,done,truncated,_=env.step(valid);assert not done and not truncated
        info,response=env.get_reward_info_and_response()
        loss=-float(reward);comfort=-.6*float(response.normalized_productivity_regret)
        energy=.2*float(response.normalized_energy_cost);carbon=.2*float(response.normalized_carbon_emission)
        sums["loss"]+=loss;sums["comfort"]+=comfort;sums["energy_carbon"]+=energy+carbon
        power=dict(fan=sum(t.blower_electrical_energy_rate for t in info.air_handler_reward_infos.values()),
            cooling=sum(abs(t.air_conditioning_electrical_energy_rate) for t in info.air_handler_reward_infos.values()),
            pump=sum(t.pump_electrical_energy_rate for t in info.boiler_reward_infos.values())+sum(abs(t.pump_electrical_energy_rate) for t in info.heat_pump_reward_infos.values()),
            boiler_gas=sum(t.natural_gas_heating_energy_rate for t in info.boiler_reward_infos.values()),
            boiler_electric=sum(abs(t.electricity_heating_energy_rate) for t in info.heat_pump_reward_infos.values()))
        ts=conv.proto_to_pandas_timestamp(info.start_timestamp);te=conv.proto_to_pandas_timestamp(info.end_timestamp)
        rf=env.reward_function;electric=rf._electricity_energy_cost;gas=rf._natural_gas_energy_cost
        de=electric.cost(ts,te,rf._max_electricity_rate)+gas.cost(ts,te,rf._max_natural_gas_rate)
        dc=electric.carbon(ts,te,rf._max_electricity_rate)+gas.carbon(ts,te,rf._max_natural_gas_rate)
        weighted_e=weighted_c=0.
        for name,w in power.items():
            tariff=gas if name=="boiler_gas" else electric
            e=.2*tariff.cost(ts,te,w)/de if de else 0.;c=.2*tariff.carbon(ts,te,w)/dc if dc else 0.
            energy_costs[name]+=e;emissions[name]+=c;weighted_e+=e;weighted_c+=c
            power_sums[name]+=w*(te-ts).total_seconds()/3.6e6
        assert np.isclose(weighted_e,energy,rtol=2e-6,atol=1e-9) and np.isclose(weighted_c,carbon,rtol=2e-6,atol=1e-9)
        bucket=("occupied" if occupied else "empty")+f":{ts.hour:02d}"
        b=by_hour.setdefault(bucket,dict(steps=0,loss=0.,comfort=0.,energy_carbon=0.));b["steps"]+=1
        b["loss"]+=loss;b["comfort"]+=comfort;b["energy_carbon"]+=energy+carbon
        if (i+1)%288==0:io.write(dest/"progress.json",dict(step=i+1,total=steps,seconds=time.monotonic()-start))
    means={k:v/steps for k,v in sums.items()};assert abs(means["loss"]-means["comfort"]-means["energy_carbon"])<1e-7
    assert policy.stats.get("guarded_steps",0)==0 and getattr(policy,"controller_errors",0)==0
    reference=row.get("reference") if stage=="diagnostics" else row.get("r2") if arm=="m1_r2" else None
    if reference and steps==8640:
        expected=cached(reference);assert all(abs(means[k]-expected[k])<1e-9 for k in means),"cached replay parity"
    io.write(output,dict(status="complete_verified",stage=stage,arm=arm,case=case,steps=steps,protocol_sha256=io.sha(OUT/"protocol.json"),
        means=means,seconds=time.monotonic()-start,guard_stats=policy.guard_stats if hasattr(policy,"guard_stats") else {},
        joint_stats=getattr(policy,"joint_stats",{}),by_hour=by_hour,
        device_kwh=power_sums,device_weighted_energy={k:v/steps for k,v in energy_costs.items()},device_weighted_carbon={k:v/steps for k,v in emissions.items()},disabled_parity_steps=steps if shadow else 0))
    print(stage,arm,previous.key(case),steps,"complete",flush=True)


def review(stage):
    p=prepare();rows=p[stage] if stage in ("screen","regression") else [dict(case=c) for c in generate()]
    values=[]
    for item in rows:
        case=item["case"];new=result(stage,"candidate",case)
        if new is None:continue
        base=cached(item["r2"]) if "r2" in item else (result(stage,"m1_r2",case) or {}).get("means")
        hot=cached(item["hot_loop"]) if "hot_loop" in item else (result(stage,"hot_loop_full",case) or {}).get("means")
        if base is None or hot is None:continue
        values.append(dict(case=case,candidate=new["means"],reference=base,hot_loop=hot,
            vs_r2_pct=100*(new["means"]["loss"]/base["loss"]-1),vs_hot_loop_pct=100*(new["means"]["loss"]/hot["loss"]-1)))
    report=dict(stage=stage,completed=len(values),total=len(rows),complete=len(values)==len(rows),cases=values,passed=False)
    if report["complete"]:
        pooled=100*(sum(v["candidate"]["loss"] for v in values)/sum(v["reference"]["loss"] for v in values)-1)
        worst=max(v["vs_r2_pct"] for v in values);worst_hot=max(v["vs_hot_loop_pct"] for v in values)
        report.update(pooled_vs_r2_pct=pooled,worst_vs_r2_pct=worst,worst_vs_hot_loop_pct=worst_hot,passed=pooled<=-1 and worst<=3 and worst_hot<=3)
    io.write(OUT/(stage+"_review.json"),report)
    return report


def run():
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    p=prepare();done=0
    def job(stage,arm,index,steps=8640):
        nonlocal done
        import psutil
        while psutil.virtual_memory().available<1.5*2**30:
            io.write(OUT/"status.json",dict(status="waiting_for_ram",stage=stage,arm=arm,index=index,completed_jobs=done));time.sleep(30)
        prepare()
        io.write(OUT/"status.json",dict(status="running",stage=stage,arm=arm,index=index,steps=steps,completed_jobs=done))
        with (OUT/"scheduler.log").open("a",encoding="utf-8") as log:
            proc=subprocess.run([sys.executable,"-u",str(SCRIPT),"--task",stage,arm,str(index),"--steps",str(steps)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            io.write(OUT/"status.json",dict(status="failed",stage=stage,arm=arm,index=index,exit_code=proc.returncode));raise RuntimeError("Worker failed; see scheduler.log")
        done+=1
    for arm in ("disabled","candidate"):job("screen",arm,0,720)
    for i in range(4):
        job("screen","candidate",i);review("screen")
    screen=review("screen")
    if not screen["passed"]:
        io.write(OUT/"status.json",dict(status="complete_screen_rejected",completed_jobs=done,reason="Locked screen gate failed; no regression/fresh/tuning."));return
    # Reprice-only ablation is diagnostic; primary selection remains joint.
    for i in range(4):job("screen","ablation",i)
    for i in range(10):job("regression","candidate",i);review("regression")
    regression=review("regression")
    if not regression["passed"]:
        io.write(OUT/"status.json",dict(status="complete_regression_rejected",completed_jobs=done));return
    with (OUT/"generation.log").open("a",encoding="utf-8") as log:
        proc=subprocess.run([sys.executable,"-u",str(SCRIPT),"--generate"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        io.write(OUT/"status.json",dict(status="failed",stage="fresh_generation",exit_code=proc.returncode))
        raise RuntimeError("Fresh cohort generation failed")
    for i in range(12):
        for arm in ("m1_r2","candidate","hot_loop_full"):job("fresh",arm,i)
        review("fresh")
    fresh=review("fresh")
    io.write(OUT/"status.json",dict(status="complete_verified",completed_jobs=done,fresh_passed=fresh["passed"],promoted=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock",action="store_true");group.add_argument("--run",action="store_true")
    group.add_argument("--task",nargs=3);group.add_argument("--generate",action="store_true");group.add_argument("--review",choices=("screen","regression","fresh"))
    parser.add_argument("--steps",type=int,choices=(720,8640),default=8640);args=parser.parse_args()
    if args.lock:prepare()
    elif args.run:run()
    elif args.generate:generate()
    elif args.review:review(args.review)
    else:task(args.task[0],args.task[1],int(args.task[2]),args.steps)

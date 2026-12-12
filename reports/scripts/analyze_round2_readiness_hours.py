"""Compare saved readiness hour buckets to R2 under the same public-clock convention."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/"experiments/round2"
SCREEN=ROOT/"room_readiness_20261211"
REPLAY=ROOT/"r2_followup_20261211/replay"
OUT=SCREEN/"hourly_analysis"
METRICS=("loss","comfort","energy_carbon")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def period(hour):
    if hour==5:return "05_prestart"
    if hour==6:return "06_first_hour"
    if 7<=hour<=9:return "07_09_followup"
    return "other_hours"


def main():
    results=[];sources={}
    for building in ("building_2026120933","building_2026120936"):
        candidate_path=SCREEN/building/"summary.json"
        candidate=read(candidate_path)
        folder=REPLAY/"g_m1_r2"/building
        baseline=read(folder/"summary.json")
        assert candidate["status"]==baseline["status"]=="complete_verified"
        fields=read(folder/"fields.json")["observation_field_names"]
        sin_i=fields.index("hod_sin_000");cos_i=fields.index("hod_cos_000")
        hours=defaultdict(lambda:dict(steps=0,loss=0.,comfort=0.,energy_carbon=0.))
        mismatches=defaultdict(int)
        trace=folder/"trace.jsonl.gz"
        assert hashlib.sha256(trace.read_bytes()).hexdigest()==baseline["trace_sha256"]
        for p in (candidate_path,folder/"summary.json"):
            sources[p.relative_to(REPO).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
        with gzip.open(trace,"rt",encoding="utf-8") as handle:
            for line in handle:
                row=json.loads(line);obs=row["observation"]
                hour=(math.atan2(obs[sin_i],obs[cos_i])%(2*math.pi))*12/math.pi
                bucket=hours[int(hour)]
                bucket["steps"]+=1
                bucket["loss"]+=row["loss"];bucket["comfort"]+=row["comfort"]
                bucket["energy_carbon"]+=row["energy"]+row["carbon"]
                timestamp_hour=datetime.fromtimestamp(row["epoch"],timezone.utc).hour
                if int(hour)!=timestamp_hour:
                    mismatches[f"{int(hour):02d} vs {timestamp_hour:02d}"]+=1
        assert sum(v["steps"] for v in hours.values())==8640
        rows=[];groups=defaultdict(lambda:dict(steps=0,loss=0.,comfort=0.,energy_carbon=0.))
        for hour in sorted(hours):
            ref=hours[hour];new=candidate["by_hour"][str(hour)]
            assert new["steps"]==ref["steps"],(building,hour,new["steps"],ref["steps"])
            delta={key:new[key]-ref[key] for key in METRICS}
            row=dict(hour=hour,steps=new["steps"],reference=ref,candidate=new,delta=delta)
            rows.append(row)
            group=groups[period(hour)];group["steps"]+=row["steps"]
            for key in METRICS:group[key]+=delta[key]
        total_ref=baseline["means"]["loss"]*8640
        for key in METRICS:
            ref=sum(v[key] for v in hours.values())/8640
            actual=sum(v[key] for v in candidate["by_hour"].values())/8640
            assert abs(ref-baseline["means"][key])<1e-9
            assert abs(actual-candidate["means"][key])<1e-9
            assert abs(sum(g[key] for g in groups.values())/8640-(actual-ref))<1e-9
        for group in groups.values():
            group["delta_pp_reference_loss"]={key:100*group[key]/total_ref for key in METRICS}
        results.append(dict(building=building,by_hour=rows,groups=dict(groups),
                            baseline_episode_loss_sum=total_ref,clock_bucket_mismatches=dict(mismatches)))
    pooled_ref=sum(r["baseline_episode_loss_sum"] for r in results)
    pooled={}
    for group in ("05_prestart","06_first_hour","07_09_followup","other_hours"):
        values={key:sum(r["groups"][group][key] for r in results) for key in METRICS}
        pooled[group]=dict(delta=values,delta_pp_reference_loss={key:100*values[key]/pooled_ref for key in METRICS})
    output=dict(cases=results,pooled_groups=pooled,source_sha256=sources,
                limits=["Matched public-clock bins exactly as saved by the candidate runner.",
                        "Floating-point clock boundaries and pre-action vs post-action timestamps can move five-minute rows between neighboring hour labels.",
                        "Hour05 aggregates weekdays and weekends; candidate receipts lack per-step mode flags.",
                        "Time-localized loss differences do not identify causal contributions of the two intervention windows. Thermal and controller state carry over.",
                        "A prestart-only vs first-hour-only ablation would be required to separate those interventions."])
    OUT.mkdir(exist_ok=True)
    (OUT/"analysis.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    lines=["Readiness minus R2; negative reduces loss.","Values below are percentage points of the two R2 episode loss sums.",""]
    for name,data in pooled.items():
        v=data["delta_pp_reference_loss"]
        lines.append(f"{name}: total {v['loss']:+.5f} pp; comfort {v['comfort']:+.5f} pp; energy/carbon {v['energy_carbon']:+.5f} pp")
    lines+=["",*output["limits"]]
    text="\n".join(lines)+"\n"
    (OUT/"summary.txt").write_text(text,encoding="utf-8")
    print(text)
    for r in results:
        print(r["building"],"boundary mismatches",r["clock_bucket_mismatches"])


if __name__=="__main__":main()

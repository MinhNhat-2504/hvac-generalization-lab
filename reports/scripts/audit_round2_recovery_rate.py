"""Audit a fixed public-observation recovery-rate forecast on frozen R2 traces."""
from pathlib import Path
from datetime import datetime,timezone
import gzip,hashlib,json,math,statistics

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/"experiments/round2/r2_followup_20261211/replay"
OUT=REPO/"experiments/round2/adaptive_readiness_20261211"


def main():
 results=[];sources={}
 for building in ("building_2026120933","building_2026120936"):
  folder=ROOT/"g_m1_r2"/building
  fields=json.loads((folder/"fields.json").read_text())
  meta=json.loads((ROOT/f"{building}_metadata.json").read_text())
  columns={k:i for i,k in enumerate(fields["observation_field_names"])}
  zones=fields["policy_zones"]
  assignment={room.replace("room_","VAV_"):ahu for ahu,rooms in meta["ahu_zone_assignments"].items() for room in rooms}
  series=[]
  trace=folder/"trace.jsonl.gz"
  sources[str(trace.relative_to(REPO))]=hashlib.sha256(trace.read_bytes()).hexdigest()
  with gzip.open(trace,"rt",encoding="utf-8") as h:
   for line in h:
    row=json.loads(line);obs=row["observation"]
    temps=[float(obs[columns[z+"_zone_air_temperature_sensor"]]) for z in zones]
    temps=[v if 150<v<450 else v*5+295 for v in temps]
    hour=(math.atan2(obs[columns["hod_sin_000"]],obs[columns["hod_cos_000"]])%(2*math.pi))*12/math.pi
    day=int(round((math.atan2(obs[columns["dow_sin_000"]],obs[columns["dow_cos_000"]])%(2*math.pi))*7/(2*math.pi)))%7
    fans=[float(obs[columns["ahs_"+assignment[z]+"_supervisor_run_command"]]) for z in zones]
    series.append(dict(t=temps,hour=hour,day=day,epoch=row["epoch"],fans=fans))
  target=float(meta["comfort_temp_window"][1])-.15
  records=[]
  for i,r in enumerate(series):
   if i<6 or i+12>=len(series) or abs(r["hour"]-5)>1e-5 or r["day"]>4:continue
   for j,zone in enumerate(zones):
    current=r["t"][j];truth=series[i+12]["t"][j]
    # Use only the past 30 minutes; declines slower than 0.01 K/min are treated as unavailable.
    slope=(current-series[i-6]["t"][j])/30
    available=all(s["fans"][j]>.5 for s in series[i-6:i+1]) and -.2<=slope<=-.01
    predicted=current+slope*60 if available else current
    records.append(dict(zone=zone,epoch=r["epoch"],current=current,truth=truth,predicted=predicted,
                        available=available,late=truth>target,
                        predicted_late=predicted>target,persistence_late=current>target))
  assert records
  scopes={}
  for name,rs in [("all",records),("available",[r for r in records if r["available"]]),
                  ("hot_now",[r for r in records if r["current"]>target])]:
   if not rs:continue
   scopes[name]=dict(samples=len(rs),late=sum(r["late"] for r in rs),
    forecast_mae=statistics.mean(abs(r["predicted"]-r["truth"]) for r in rs),
    persistence_mae=statistics.mean(abs(r["current"]-r["truth"]) for r in rs),
    false_ready=sum(r["late"] and not r["predicted_late"] for r in rs),
    persistence_false_ready=sum(r["late"] and not r["persistence_late"] for r in rs))
  results.append(dict(building=building,availability=sum(r["available"] for r in records)/len(records),scopes=scopes))
 OUT.mkdir(exist_ok=True)
 result=dict(formula="Past 30-min temperature decline, AHU continuously on, slope -0.2 to -0.01 K/min; forecast 60 min; persistence fallback. Fixed before evaluation.",results=results,source_sha256=sources,
             limits=["Future public temperatures used only as labels.","Closed-loop R2 data does not predict candidate-policy performance.","Room samples share days/buildings; no independence assumption."])
 (OUT/"rate_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(results,indent=2))


if __name__=="__main__":main()

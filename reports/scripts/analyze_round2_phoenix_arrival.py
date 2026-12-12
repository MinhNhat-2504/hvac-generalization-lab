"""Read completed Phoenix traces to compare arrival temperatures and native commands."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/round2/r2_followup_20261211/replay"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def natural(name):
    return int(name.rsplit("_", 1)[1])


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if values else None


def analyze(path):
    receipt = read(path)
    assert receipt["status"] == "complete_verified"
    building, arm = receipt["case"]["building"], receipt["arm"]
    meta = read(ROOT / f"{building}_metadata.json")
    fields = read(path.parent / "fields.json")
    col = {n: i for i, n in enumerate(fields["observation_field_names"])}
    norm = meta["observation_normalization_metadata"]
    native = meta["action_normalization_metadata"]
    continuous, discrete = {}, {}
    native_by_key = {}
    for device, name in meta["device_action_tuples"]:
        target = discrete if "run_command" in name else continuous
        key = name if device in ("ahs", "hws") else f"{device}_{name}"
        native_by_key[key] = native[name]
        target[key] = len(target)
    ahus = sorted(meta["ahu_zone_assignments"], key=natural)
    zone_ahu = {room: (a, ahu) for a, ahu in enumerate(ahus) for room in meta["ahu_zone_assignments"][ahu]}
    policy_zone = {fields["device_to_zone"][v]: j for j, v in enumerate(fields["policy_zones"])}
    high = float(meta["comfort_temp_window"][1])
    low = float(meta["comfort_temp_window"][0])

    def decode_obs(obs, key):
        value = float(obs[col[key]])
        if "temperature" in key and 150 < value < 450:
            return value
        for kind in sorted(norm, key=len, reverse=True):
            if key.endswith(kind):
                return value * norm[kind]["sample_std"] + norm[kind]["sample_mean"]
        return value

    def command(row, key):
        if key in discrete:
            return float(row["action"]["discrete_action"][discrete[key]])
        value = float(row["action"]["continuous_action"][continuous[key]])
        n = native_by_key[key]
        fraction = (value - n["min_normalized_value"]) / (n["max_normalized_value"] - n["min_normalized_value"])
        return n["min_native_value"] + fraction * (n["max_native_value"] - n["min_native_value"])

    bins, zones = defaultdict(list), defaultdict(list)
    selected_timeline = []
    selected_rooms = {"room_30", "room_27", "room_41"} if building.endswith("33") else {"room_61", "room_24"}
    compact, arrivals, seen_dates = [], [], set()
    trace = path.parent / "trace.jsonl.gz"
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == receipt["trace_sha256"]
    with gzip.open(trace, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            obs = row["observation"]
            dt = datetime.fromtimestamp(row["epoch"], timezone.utc)
            now = obs[col["comfort_mode_now"]] > .5
            count = obs[col["num_occupants"]]
            if count > 0 and dt.date().isoformat() not in seen_dates:
                arrivals.append(dict(step=row["step"], time=dt.isoformat(), initial_episode=row["step"]==0))
                seen_dates.add(dt.date().isoformat())
            state = row["state"]
            room_rows = []
            for room, truth in row["zone_truth"].items():
                a, ahu = zone_ahu[room]
                device = room.replace("room_", "VAV_")
                j = policy_zone.get(room)
                hot = max(0., truth["temperature"] - truth["cool_setpoint"])
                cold = max(0., truth["heat_setpoint"] - truth["temperature"])
                released = False
                if j is not None and state.get("released", [])[j] and state.get("debug") is not None:
                    debug = state["debug"]
                    released = bool(now and (debug[1][j] < low or debug[2][j] > high))
                scale = state.get("price_scale", [])
                debug = state.get("debug")
                record = dict(
                    active_margin_k=(high-debug[2][j]) if debug is not None and j is not None else None,
                    estimate_minus_reading_k=(debug[0][j]-debug[3][j]) if debug is not None and j is not None else None,
                    zone_observed_pre_k=decode_obs(obs, f"{device}_zone_air_temperature_sensor"),
                    temperature_k=truth["temperature"],
                    daytime_hot_gap_k=max(0., truth["temperature"] - high),
                    occupied_gap_person_steps=(hot+cold)*truth["people"] if now else 0.,
                    occupied=float(now and truth["people"]>0),
                    false_release=float(released and truth["people"]>0),
                    price_scale=scale[a] if scale else 1.,
                    cap=float(bool(scale) and scale[a]>=8-1e-9),
                    fan_command=command(row, f"{ahu}_supervisor_run_command"),
                    sat_command_k=command(row, f"{ahu}_supply_air_temperature_setpoint"),
                    sat_observed_k=decode_obs(obs, f"ahs_{ahu}_supply_air_temperature_sensor"),
                    pressure_command_pa=command(row, f"{ahu}_supply_air_static_pressure_setpoint"),
                    damper_command=command(row, f"{device}_supply_air_damper_percentage_command"),
                    zone_flow_capacity=float(obs[col[f"{device}_supply_air_flowrate_setpoint"]]),
                    ahu_flow_reported=decode_obs(obs, f"ahs_{ahu}_supply_air_flowrate_sensor"),
                    reheat_command=command(row, f"{device}_reheat_valve_percentage_command"),
                )
                record["pressure_at_action_max"] = float(record["pressure_command_pa"] >=
                    native_by_key[f"{ahu}_supply_air_static_pressure_setpoint"]["max_native_value"] - 1e-4)
                record["damper_at_action_max"] = float(record["damper_command"] >=
                    native_by_key[f"{device}_supply_air_damper_percentage_command"]["max_native_value"] - 1e-5)
                if room in selected_rooms and 4 <= dt.hour < 10:
                    selected_timeline.append(dict(record, zone=room, step=row["step"], epoch=row["epoch"], people=truth["people"]))
                if record["occupied"]:
                    key = f"{dt.hour:02d}"
                    bins[key].append(record)
                    zones[f"{room}/{key}"].append(record)
                room_rows.append(record)
            entry = {k:mean(room_rows,k) for k in room_rows[0]}
            entry.update(step=row["step"], epoch=row["epoch"], comfort=row["comfort"], energy=row["energy"],
                         carbon=row["carbon"], loss=row["loss"], occupancy=float(count), now=bool(now))
            compact.append(entry)
    assert len(compact)==8640
    for event in arrivals:
        i=event["step"]
        event["pre30"]={k:mean(compact[max(0,i-6):i],k) for k in compact[0] if isinstance(compact[0][k],(float,int))}
        event["first60"]={k:mean(compact[i:i+12],k) for k in compact[0] if isinstance(compact[0][k],(float,int))}
        event["first180"]={k:mean(compact[i:i+36],k) for k in compact[0] if isinstance(compact[0][k],(float,int))}
        event["first60_comfort_sum"]=sum(r["comfort"] for r in compact[i:i+12])
    def summarize(records):
        return dict(samples=len(records),**{k:mean(records,k) for k in records[0]})
    output=dict(building=building,arm=arm,arrivals=arrivals,
                occupied_by_hour={h:summarize(r) for h,r in bins.items()},
                occupied_zone_by_hour={h:summarize(r) for h,r in zones.items()},
                timeline=compact, selected_zone_timeline=selected_timeline,
                limits=["Observations precede the action; zone truth follows the environment step.",
                        "VAV supply_air_flowrate_setpoint exposes max_air_flow_rate (capacity), not actual zone flow.",
                        "The AHU supply_air_temperature_sensor exposes its previous SAT setpoint, not a physical outlet sensor.",
                        "Action saturation is distinct from a physical equipment capacity limit.",
                        "No counterfactual perturbation is performed."])
    destination=ROOT/"arrival"/f"{building}__{arm}.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(building,arm,'arrivals',len(arrivals),'hour06',output["occupied_by_hour"].get("06"),flush=True)


if __name__ == "__main__":
    for path in sorted(ROOT.glob("*/*/summary.json")):
        analyze(path)

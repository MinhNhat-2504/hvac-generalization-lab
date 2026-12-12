"""Source/observability audit plus synthetic parity with frozen native coil.

No exposed rollout outcome is fitted or used as an input to the hypothesis.
Native objects below are synthetic test fixtures, never controller inputs.
"""
import ast
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace,MethodType
from round2_saturating_reheat import coil_heat_w

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/public_reheat_proxy'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def observable_fields(path):
    tree=ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='observable_fields' for t in node.targets):
            return [k.value if isinstance(k,ast.Constant) else k.attr for k in node.value.keys]
    raise ValueError('No observable field declaration')


def main():
    sys.path.insert(0,str(ROOT))
    from smart_buildings.smart_control.simulator.vav import Vav
    from smart_buildings.smart_control.simulator.hot_water_system import HotWaterSystem
    from run_round2_baselines import check
    check(ROOT)
    sim=ROOT/'smart_buildings/smart_control/simulator'
    evaluate=ROOT/'smart_buildings/evaluate.py'
    tree=ast.parse(evaluate.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create_building_meta_data')
    ret=next(n for n in ast.walk(fn) if isinstance(n,ast.Return) and isinstance(n.value,ast.Dict))
    keys=[k.value for k in ret.value.keys if isinstance(k,ast.Constant)]
    fields={n:observable_fields(sim/(n+'.py')) for n in ('vav','hot_water_system','pump')}
    assert not any('flow' in n.lower() for n in fields['hot_water_system']+fields['pump'])
    assert not any(any(x in k for x in ('reheat_max','header_resistance','discharge')) for k in keys)
    rng=random.Random(20261203);errors=[]
    for _ in range(256):
        v=rng.choice([0.,.1,.3,1.]);kv=rng.choice([.01,.108,1.])
        total=v*kv+rng.choice([0.,.05,1.]);p=rng.choice([0.,.1,.5,2.]);h=rng.choice([0.,.3,2.])
        air=rng.choice([0.,.001,.05,1.]);sat=rng.choice([280.,300.,310.]);water=rng.choice([275.,305.,330.]);limit=rng.choice([303.15,308.15])
        loop=SimpleNamespace(_header_resistance=h)
        flow=HotWaterSystem._calculate_flow_rate(loop,p,total)
        fixture=SimpleNamespace(flow_rate_demand=air,reheat_flow_factor=v*kv,
            _max_discharge_air_temperature=limit,
            _hot_water_system=SimpleNamespace(flow_factor_sum=total,total_flow_rate=flow))
        fixture._reheat_flow_rate=MethodType(Vav._reheat_flow_rate,fixture)
        fixture._reheat_effectiveness=MethodType(Vav._reheat_effectiveness,fixture)
        native=Vav.compute_reheat_energy_rate(fixture,sat,water)
        proxy=coil_heat_w(air_flow_m3s=air,supply_air_k=sat,water_k=water,valve_fraction=v,
            pressure_bar=p,total_valve_kv=total,valve_kv=kv,header_resistance=h,discharge_limit_k=limit)
        errors.append(abs(proxy-native))
        if abs(proxy-native)>1e-9*max(1,abs(native)):raise ValueError('Native coil parity failed')
    sources=[evaluate,sim/'vav.py',sim/'hot_water_system.py',sim/'pump.py',sim/'constants.py',
             sim/'simulator_flexible_floor_plan.py',REPO/'reports/scripts/round2_room_dynamics.py',
             Path(__file__),REPO/'reports/scripts/round2_saturating_reheat.py',
             REPO/'reports/scripts/test_round2_saturating_reheat.py']
    result=dict(status='complete_verified',scope='Source and structural observability audit; synthetic native-law tests only. No new rollout, parameter identification, comfort or Kaggle improvement.',
        source_sha256={str(p.relative_to(REPO)).replace('\\','/'):sha(p) for p in sources},
        metadata_keys=keys,observable_fields=fields,synthetic_native_cases=len(errors),maximum_native_error_w=max(errors),
        unidentified_parameters=['per-valve Kv','header resistance','per-device discharge limit'],
        default_discharge_limit_k=308.15,default_is_not_metadata_guarantee=True,
        public_total_water_flow_sensor=False,exact_public_proxy_established=False,
        previous_proxy_issues=['linear valve response misses saturation','uses water minus zone temperature rather than water minus coil inlet','omits water-pressure and loop-coupling dependence','HWS run command multiplier is not a gate in the native coil equation; stored hot water can matter'],
        qualification='offline parameterized law only; unknown hydraulic parameters remain mandatory; not connected to PI/hold or V12')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'verified_review.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('PUBLIC_REHEAT_AUDIT_VERIFIED',len(errors),'native-law cases; maximum error W',max(errors),flush=True)


if __name__=='__main__':main()

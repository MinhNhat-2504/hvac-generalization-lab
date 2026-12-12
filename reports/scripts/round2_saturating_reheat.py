"""Offline coil-law hypothesis, NOT an identified public-input controller.

Runtime arguments must come from public observations/actions or explicitly
declared hypotheses. Kv, header resistance and discharge limit are REQUIRED:
the participant metadata does not establish these building-specific values.
No simulator object, reward, private telemetry or source config is accepted.
Temperatures are kelvin, pressure bar, flows m3/s, valve Kv m3/hour.
"""
import math


def coil_heat_w(*, air_flow_m3s, supply_air_k, water_k, valve_fraction,
                pressure_bar, total_valve_kv, valve_kv,
                header_resistance, discharge_limit_k):
    values=locals()
    if not all(math.isfinite(float(v)) for v in values.values()):
        raise ValueError('Inputs must be finite')
    if (air_flow_m3s<0 or pressure_bar<0 or total_valve_kv<0 or valve_kv<0
            or header_resistance<0 or not 0<=valve_fraction<=1):
        raise ValueError('Invalid physical inputs')
    own_kv=valve_fraction*valve_kv
    if own_kv>total_valve_kv+1e-12:
        raise ValueError('Total valve Kv must include this valve')
    ca=1006.*1.2*air_flow_m3s
    if ca<=0 or total_valve_kv==0:
        return 0.
    water_flow=own_kv*math.sqrt(pressure_bar/(1+total_valve_kv**2*header_resistance))/3600.
    cw=4180.*1000.*water_flow
    gap=water_k-supply_air_k
    effectiveness=min(1.,cw/ca)
    if gap>0:
        effectiveness=min(effectiveness,max(discharge_limit_k-supply_air_k,0.)/gap)
    return effectiveness*ca*gap

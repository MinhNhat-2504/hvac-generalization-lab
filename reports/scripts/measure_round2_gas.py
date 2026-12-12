"""Read-only energy-balanced tank instrumentation around unchanged V12."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import energy_campaign_worker as base
REPO=base.REPO;OUT=REPO/'experiments/round2/gas_campaign_20261205'
def worker(task):
    root=base.ROOT;sys.path.insert(0,str(root))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import boiler
    original=ev.load_hybrid_environment;rows=[]
    def loader(*args,**kwargs):
        env=original(*args,**kwargs);tank=env.building.simulator.hvac.hot_water_system._heat_source
        assert tank.energy_balance,'Explicitenergybalancedmeasurementrequired'
        draw=tank.apply_heat_draw;step=env.step
        def instrument(coil_heat_w,outside_temp,duration_s):
            old=float(tank._current_temperature);loss=tank.compute_thermal_dissipation_rate(old,outside_temp);C=boiler.constants.WATER_HEAT_CAPACITY*boiler.constants.WATER_DENSITY*tank._water_capacity
            draw(coil_heat_w,outside_temp,duration_s)
            storage=C*(tank._current_temperature-old)/duration_s;burner=float(tank._burner_heat_rate)
            residual=burner-coil_heat_w-loss-storage
            assert abs(residual)<1e-6+1e-10*abs(burner)
            rows.append(dict(step=len(rows),coil_heat_w=float(coil_heat_w),shell_loss_w=float(loss),tank_storage_w=float(storage),tank_charge_w=max(float(storage),0.),tank_discharge_w=max(-float(storage),0.),burner_w=burner,balance_residual_w=float(residual),tank_before_K=old,tank_after_K=float(tank._current_temperature),water_setpoint_K=float(tank._supply_water_temperature_setpoint),ambient_K=float(outside_temp),duration_s=float(duration_s)))
        tank.apply_heat_draw=instrument
        def checked(action):
            n=len(rows);result=step(action);assert len(rows)==n+1,'Exactlyoneheatdrawperstep';return result
        env.step=checked;return env
    ev.load_hybrid_environment=loader;base.OUT=OUT
    try:base.worker(task)
    finally:ev.load_hybrid_environment=original
    t=base.read(task);assert len(rows)==t['steps'];dest=OUT/'jobs'/base.key(t)
    with dest.with_suffix('.gas.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Actualbilledgas comesfromsamejobsteptrace, notinferredsetpoint demand.
    with dest.with_suffix('.csv').open() as f:meter=list(csv.DictReader(f))
    for row,m in zip(rows,meter):assert np.isclose(row['burner_w']*row['duration_s']/3.6e6,float(m['boiler_gas_kwh']),rtol=2e-6,atol=1e-9)
    totals={n:sum(r[n]*r['duration_s']/3.6e6 for r in rows) for n in ('coil_heat_w','shell_loss_w','tank_storage_w','tank_charge_w','tank_discharge_w','burner_w')}
    base.write(dest.with_suffix('.gas.json'),dict(status='complete_verified',task=t,kwh=totals,trace_sha256=base.sha(dest.with_suffix('.gas.csv')),scalar_parity_steps=base.read(dest.with_suffix('.json'))['cached_reference_steps_checked'],scope='Signedtankstorage;chargeANDdischargearesubcomponents,NOTadditionalgas. Coil+shell+signedstorage=burner. PrivatediagnosticONLY,nochangedaction/simulator equation.'))
    print('GAS_BALANCE_COMPLETE',json.dumps(totals),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args();worker(Path(a.task).resolve())
if __name__=='__main__':main()

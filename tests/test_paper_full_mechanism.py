import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/scripts'))
from paper_full_mechanism import make_controller, summarize_mechanism
from hvaclab.pipeline_entry import register
from hvaclab.registry import _VARIANTS
import test_cooling_lift as fixture

class FullMechanismTest(unittest.TestCase):
    def test_four_component_factories_and_unknown_arm(self):
        register();params=dict(_VARIANTS['damper12_mid'][1])
        for arm,p,r in [('static',False,0.),('projection_only',True,0.),('reserve_only',False,.2),('full',True,.2)]:
            policy=make_controller(fixture.meta(),None,params,arm)
            self.assertEqual(policy.project_lift,p);self.assertEqual(policy.reserve_fraction,r)
            self.assertTrue(policy.flow_equivalent);self.assertTrue(policy.cooling_lift)
            self.assertFalse(policy.comfort_guard);self.assertEqual(policy._zone_integral,{})
        with self.assertRaises(ValueError):make_controller(fixture.meta(),None,params,'best_after_test')
        with self.assertRaises(ValueError):make_controller(fixture.meta(),None,params,'request_pressure')
    def test_negative_cooling_is_billed_per_device_without_cancellation(self):
        from paper_full_mechanism import billed_watts
        from types import SimpleNamespace as S
        info=S(air_handler_reward_infos={'a':S(blower_electrical_energy_rate=3.,air_conditioning_electrical_energy_rate=-20.),'b':S(blower_electrical_energy_rate=4.,air_conditioning_electrical_energy_rate=10.)},
            boiler_reward_infos={'b':S(pump_electrical_energy_rate=2.,natural_gas_heating_energy_rate=50.)},
            heat_pump_reward_infos={'h':S(pump_electrical_energy_rate=-1.,electricity_heating_energy_rate=-5.)})
        meters=billed_watts(info)
        self.assertEqual(meters['cooling'],30.);self.assertEqual(meters['blower'],7.)
        self.assertEqual(meters['pump'],3.);self.assertEqual(meters['heatpump'],5.)
    def row(self,epoch=300):
        return dict(epoch=epoch,dt_seconds=300,run=[1],pump=1,parent_run=[0],hold=[True],heat_override=[False],refreshed=[False],new_hold=[False],hold_left=[8],starts=[1],stops=[0],pump_start=1,weighted_energy=.03,watts=dict(blower=120.,cooling=240.,pump=12.,gas=360.,heatpump=0.))
    def test_meter_units_not_normalized_cost(self):
        out=summarize_mechanism([self.row()]);self.assertEqual(out['metered_Wh']['blower'],10.)
        self.assertEqual(out['metered_Wh']['gas'],30.);self.assertEqual(out['weighted_energy_sum'],.03)
        self.assertAlmostEqual(out['ahu_handler_hours'],1/12);self.assertEqual(out['ahu_starts'],1)
    def test_clock_partition_nonfinite_rejected(self):
        for mutate in (lambda r:r.update(epoch=900),lambda r:r['parent_run'].__setitem__(0,1),lambda r:r['watts'].update(blower=float('nan'))):
            row=self.row(600);mutate(row)
            with self.assertRaises(ValueError):summarize_mechanism([self.row(),row])
    def test_old_full_budget_locked_without_counting_v10_as_00(self):
        import json
        p=Path(__file__).resolve().parents[1]/'reports/paper_submission/generated/full_factorial/plan.json'
        d=json.loads(p.read_text());self.assertEqual(len(d['stress_tasks']),40);self.assertEqual(len(d['smoke_tasks']),5)
        self.assertEqual(set(d['arms']),{'V10','static','projection_only','reserve_only','full'})

class FullRecordSaveTest(unittest.TestCase):
    def test_all_five_real_controllers_reach_validated_trace_and_meter_save(self):
        import json,uuid
        from unittest.mock import patch
        from types import SimpleNamespace as S
        import pandas as pd
        import run_paper_full_factorial as runner
        import paper_full_mechanism as helper
        from smart_buildings import evaluate as ev
        register();repo=Path(__file__).resolve().parents[1]
        relative=Path('experiments/runs/full_factorial_save_regression')/uuid.uuid4().hex
        folder=repo/relative;folder.mkdir(parents=True)
        arms=['V10','static','projection_only','reserve_only','full']
        tasks=[dict(kind='smoke',building='fixture',weather='fixture',policy=a,delay_steps=0,steps=24) for a in arms]
        plan=dict(smoke_tasks=tasks,stress_tasks=[],tradeoff_tasks=[],smoke_scenarios='synthetic',references={},v10_parameters=dict(_VARIANTS['damper12_mid'][1]))
        runner.write(folder/'plan.json',plan)
        class Env:
            def __init__(self):
                self.current_simulation_timestamp=pd.Timestamp('2023-01-02 09:00')
                self.building=S(simulator=S(hvac=S(vavs={})))
            def action_spec(self):return None
            def reset(self):return fixture.CoolingLiftTest().obs(),{}
            def step(self,a):
                self.current_simulation_timestamp+=pd.Timedelta(seconds=300)
                return fixture.CoolingLiftTest().obs(),-.016,False,False,{}
            def get_reward_info_and_response(self):
                return S(start_timestamp=S(seconds=int(self.current_simulation_timestamp.value/1e9),nanos=0)),S(total_occupancy=1,normalized_productivity_regret=-.01,normalized_energy_cost=.02,normalized_carbon_emission=.03,agent_reward_value=-.016)
        class Observer:
            def __init__(self,env,policy):self.series=[]
            def capture(self,a,obs=None):pass
            def observe(self,info,response):
                self.series.append(dict(epoch=info.start_timestamp.seconds,dt_seconds=300,watts={k:1. for k in ('blower','cooling','pump','gas','heatpump')},run=[1],parent_run=[1],heat_override=[0],hold_left=[0],pump=1,hold=[0],starts=[0],stops=[0],pump_start=0,refreshed=[0],new_hold=[0],weighted_energy=.004))
            def close(self):pass
            def report(self):return helper.summarize_mechanism(self.series)
        meta=fixture.meta();meta['time_zone']='UTC'
        with patch.object(runner,'PLAN',relative/'plan.json'),patch.object(runner,'RUN',relative),patch.object(runner,'check_sources'),patch.object(ev,'load_hybrid_environment',side_effect=lambda p:Env()),patch.object(ev,'create_building_meta_data',return_value=meta),patch.object(ev,'validate_action',side_effect=lambda a,s:a),patch.object(helper,'PhysicalMechanismObserver',Observer):
            for t in tasks:
                output=folder/(t['policy']+'.result.json');descriptor=folder/(t['policy']+'.job.json')
                runner.write(descriptor,dict(task=t,result_path=str(output),plan_sha256=runner.sha(folder/'plan.json')))
                runner.run_job(repo,descriptor)
                d=runner.item_valid(dict(task=t,result=output,kind='smoke'),repo,plan)
                self.assertEqual(d['shadow_action_parity_steps'],24)
                self.assertEqual(d['mechanism_summary']['steps'],24)
                self.assertTrue(output.exists());self.assertTrue(output.with_suffix('.mechanism.json').exists())

if __name__=='__main__':unittest.main()

"""Latency causality, unchanged non-temperature inputs, budgets and factorial signs."""
from pathlib import Path
import sys
import copy
import json
import uuid
from unittest.mock import patch
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/scripts'))
from paper_robustness_tools import TemperatureDelay,set_factorial,interaction,tail_metrics,full_tasks,policy_beta

class RobustnessTest(unittest.TestCase):
    def test_zero_delay_bitwise_and_no_alias(self):
        raw=np.array([1.,2.,3.,4.],dtype=np.float32);d=TemperatureDelay([1,3],0)
        y=d.apply(raw);np.testing.assert_array_equal(y,raw);y[0]=99;self.assertEqual(raw[0],1.)

    def test_only_selected_channels_are_delayed_without_future_leak(self):
        for lag in (1,2):
            d=TemperatureDelay([1],lag)
            for t in range(7):
                raw=np.array([100+t,10+t,200+t],dtype=np.float32);y=d.apply(raw)
                self.assertEqual(y[1],10+max(0,t-lag));self.assertEqual(y[0],raw[0]);self.assertEqual(y[2],raw[2])
                self.assertLessEqual(len(d.history),lag+1)

    def test_reset_erases_previous_building_and_invalid_inputs_rejected(self):
        d=TemperatureDelay([1],2);d.apply([1.,55.]);d.reset();self.assertEqual(d.apply([1.,12.])[1],12.)
        for lag in (-1,3,True,1.0):
            with self.assertRaises(ValueError):TemperatureDelay([0],lag)
        with self.assertRaises(ValueError):TemperatureDelay([],1)
        with self.assertRaises(ValueError):TemperatureDelay([2],1).apply([0.])
        with self.assertRaises(ValueError):TemperatureDelay([0],1).apply([float('nan')])

    def test_factorial_changes_flags_without_clearing_memory(self):
        for p in (0,1):
            for r in (0,1):
                x=SimpleNamespace(_zone_integral={'v':3},_hold_left=[9],_previous_lift_temperatures={'v':297},project_lift=True,reserve_fraction=.2)
                set_factorial(x,p,r)
                self.assertEqual(x._zone_integral,{'v':3});self.assertEqual(x._hold_left,[9]);self.assertEqual(x._previous_lift_temperatures,{'v':297})
                self.assertEqual(x.project_lift,bool(p));self.assertEqual(x.reserve_fraction,.2*r)

    def test_factorial_interaction_has_declared_difference_sign(self):
        self.assertEqual(interaction(dict(p0r0=10,p0r1=8,p1r0=7,p1r1=5)),0)
        self.assertEqual(interaction(dict(p0r0=10,p0r1=8,p1r0=7,p1r1=4)),-1)
        with self.assertRaises(ValueError):interaction(dict(p0r0=1))

    def test_budget_does_not_duplicate_shared_zero_delay_reference(self):
        stress,trade=full_tasks(['b0','b1','b2','b3'])
        self.assertEqual(len(stress),48);self.assertEqual(len(trade),24)
        identity=lambda t:(t['building'],t['weather'],t['policy'],t['delay_steps'])
        self.assertEqual(len({identity(t) for t in stress+trade}),72)
        self.assertEqual({t['policy'] for t in trade},{'reserve00','reserve05','reserve10'})
        self.assertEqual(policy_beta('reserve20'),.2)
        with self.assertRaises(ValueError):policy_beta('reserve30')

    def test_tail_small_samples_and_nonfinite_rejection(self):
        x=tail_metrics(list(range(20)));self.assertEqual(x['worst5_mean'],19);self.assertEqual(x['worst5_steps'],1)
        self.assertAlmostEqual(x['p95'],18.05)
        for x in ([],[float('nan')],[float('inf')]):
            with self.assertRaises(ValueError):tail_metrics(x)

    def test_full_result_validation_rejects_bad_clock_and_false_parity(self):
        from run_paper_robustness import valid_full
        task=dict(kind='smoke',building='b',weather='w',policy='V10',delay_steps=0,steps=24)
        rows=[[1000+(i+1)*300,-.006,.002,.003,.001,True] for i in range(24)]
        d=dict(status='complete_verified',task=task,plan_sha256='lock',initial_epoch=1000,
            sums=dict(steps=24,reward=-.006*24,comfort=.002*24,energy=.003*24,carbon=.001*24),
            means=dict(loss=.006,comfort=.002,energy=.003,carbon=.001),shadow_action_parity_steps=24,
            delay=dict(steps=0,calls=24),allocation_audit=dict(checked_zone_steps=0,max_relative_actual_flow_error=0.,max_relative_cooling_error=0.,max_supply_error_K=0.),
            morning_comfort={'day':dict(steps=24)},occupied_tail=tail_metrics([.002]*24))
        valid_full(d,task,dict(references={}), 'lock',rows)
        bad=copy.deepcopy(rows);bad[0][0]+=300
        with self.assertRaises(ValueError):valid_full(d,task,dict(references={}), 'lock',bad)
        d['shadow_action_parity_steps']=23
        with self.assertRaises(ValueError):valid_full(d,task,dict(references={}), 'lock',rows)

    def test_real_controller_diagnostics_are_optional_for_v10(self):
        from run_paper_robustness import controller_diagnostics,make_policy
        from hvaclab.pipeline_entry import register
        from hvaclab.registry import _VARIANTS
        import test_cooling_lift as fixture
        register();plan=dict(v10_parameters=dict(_VARIANTS['damper12_mid'][1]))
        v10=make_policy(fixture.meta(),None,plan,'V10')
        self.assertFalse(callable(getattr(v10,'hold_report',None)))
        self.assertEqual(json.loads(json.dumps(controller_diagnostics(v10))),{})
        reserve=make_policy(fixture.meta(),None,plan,'reserve20')
        self.assertIn('reserve_zone_steps',controller_diagnostics(reserve))

    def test_v10_job_reaches_trace_validation_and_result_json_save(self):
        # Exercise the entire worker's record-writing path with the real V10
        # policy and a synthetic deterministic environment; no efficacy data.
        import pandas as pd
        import run_paper_robustness as runner
        import test_cooling_lift as fixture
        from smart_buildings import evaluate as ev
        from hvaclab.pipeline_entry import register
        from hvaclab.registry import _VARIANTS
        register();repo=Path(__file__).resolve().parents[1]
        relative=Path('experiments/runs/robustness_save_regression')/uuid.uuid4().hex
        folder=repo/relative;folder.mkdir(parents=True)
        task=dict(kind='smoke',building='fixture',weather='fixture',policy='V10',delay_steps=0,steps=24)
        plan=dict(smoke_tasks=[task],stress_tasks=[],tradeoff_tasks=[],smoke_scenarios='synthetic',references={},v10_parameters=dict(_VARIANTS['damper12_mid'][1]))
        runner.write(folder/'plan.json',plan)
        runner.write(folder/'job.json',dict(task=task,result_path=str(folder/'job.result.json'),plan_sha256=runner.sha(folder/'plan.json')))
        class SyntheticEnv:
            def __init__(self):
                self.current_simulation_timestamp=pd.Timestamp('2023-01-02 09:00')
                self.building=SimpleNamespace(simulator=SimpleNamespace(hvac=SimpleNamespace(vavs={})))
            def action_spec(self):return None
            def reset(self):return fixture.CoolingLiftTest().obs(),{}
            def step(self,action):
                self.current_simulation_timestamp+=pd.Timedelta(seconds=300)
                return fixture.CoolingLiftTest().obs(),-.016,False,False,{}
            def get_reward_info_and_response(self):
                info=SimpleNamespace(start_timestamp=SimpleNamespace(seconds=int(self.current_simulation_timestamp.value/1e9),nanos=0))
                response=SimpleNamespace(total_occupancy=1,normalized_productivity_regret=-.01,normalized_energy_cost=.02,normalized_carbon_emission=.03,agent_reward_value=-.016)
                return info,response
        meta=fixture.meta();meta['time_zone']='UTC'
        with patch.object(runner,'PLAN',relative/'plan.json'),patch.object(runner,'RUN',relative),patch.object(runner,'check_sources'),patch.object(ev,'load_hybrid_environment',return_value=SyntheticEnv()),patch.object(ev,'create_building_meta_data',return_value=meta),patch.object(ev,'validate_action',side_effect=lambda a,s:a):
            runner.run_job(repo,folder/'job.json')
            result=runner.read(folder/'job.result.json')
            self.assertEqual(result['status'],'complete_verified')
            self.assertEqual(result['shadow_action_parity_steps'],24)
            self.assertFalse(result['diagnostics_available']);self.assertEqual(result['diagnostics'],{})
            runner.valid_full(result,task,plan,runner.sha(folder/'plan.json'),runner.read(folder/'job.result.trace.json'))

if __name__=='__main__':unittest.main()

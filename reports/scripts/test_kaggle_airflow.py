"""Standalone/reset/parity and score gates for the isolated allocation queue."""
import ast
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[2]/'tests')]
import run_kaggle_airflow as r
from kaggle_airflow_policy import KaggleAirflowPolicy
from hvaclab.pipeline_entry import register
from hvaclab.registry import _VARIANTS,resolve_policy
from test_cooling_lift import meta,CoolingLiftTest

class AirflowTests(unittest.TestCase):
    def setUp(self):
        register();self.p=dict(v10_parameters=_VARIANTS['damper12_mid'][1],settings=r.SETTINGS)

    def test_all_standalones_compile_without_project_imports(self):
        for arm in r.SETTINGS:
            source=r.standalone(arm,self.p);ns={};exec(compile(source,arm,'exec'),ns)
            self.assertIn('FinalPolicy',ns)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node,ast.ImportFrom):self.assertFalse((node.module or '').startswith(('hvaclab','reports')))

    def test_flattened_matches_runtime_across_history_and_reset(self):
        for arm,setting in r.SETTINGS.items():
            source=r.standalone(arm,self.p);ns={};exec(compile(source,arm,'exec'),ns)
            runtime=KaggleAirflowPolicy(meta(),None,**self.p['v10_parameters'],**setting)
            flat=ns['FinalPolicy'](meta(),None)
            for j in range(80):
                obs=CoolingLiftTest().obs();obs[6:10]=295.+(j%8)*.4
                a,b=runtime.get_action(obs),flat.get_action(obs)
                for k in a:np.testing.assert_array_equal(a[k],b[k])
                self.assertTrue(np.all(np.abs(a['continuous_action'])<=1))
            runtime.reset();flat.reset()
            a,b=runtime.get_action(CoolingLiftTest().obs()),flat.get_action(CoolingLiftTest().obs())
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(runtime.hold_steps,432)

    def test_disabled_matches_v10_through_heating_and_cooling(self):
        p=KaggleAirflowPolicy(meta(),None,**self.p['v10_parameters'],**r.SETTINGS['control'])
        q=resolve_policy('damper12_mid')(meta(),None)
        for temperature in (290.,294.,297.,300.,296.)*30:
            obs=CoolingLiftTest().obs();obs[6:10]=temperature
            a,b=p.get_action(obs),q.get_action(obs)
            for k in a:np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(p.changed_action_steps,0)

    def test_no_metadata_capacity_uses_inherited_safe_fallback(self):
        m=meta();m['observation_field_names']=m['observation_field_names'][:-6]
        settings=r.SETTINGS['projected_reserve20']
        p=KaggleAirflowPolicy(m,None,**self.p['v10_parameters'],**settings)
        p.get_action(CoolingLiftTest().obs()[:-6])
        self.assertEqual(p.lift_handler_steps,0)

    def test_gate_needs_mean_comfort_and_worst_case_guards(self):
        refs=[dict(loss=.1,comfort=.02)]*2
        good=[dict(means=dict(loss=.09,comfort=.019))]*2
        self.assertTrue(r.gate(good,refs,.02)['passed'])
        bad=[dict(means=dict(loss=.09,comfort=.03))]*2
        self.assertFalse(r.gate(bad,refs,.02)['passed'])
        bad=[dict(means=dict(loss=.106,comfort=.01)),dict(means=dict(loss=.01,comfort=.01))]
        self.assertFalse(r.gate(bad,refs,.02)['passed'])
        with self.assertRaises(ValueError):r.gate([],refs,.02)
        with self.assertRaises(ValueError):r.gate([dict(means=dict(loss=float('nan'),comfort=.01))],refs[:1],.02)

if __name__=='__main__':unittest.main()

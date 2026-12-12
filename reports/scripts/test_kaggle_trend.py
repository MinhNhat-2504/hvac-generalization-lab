from pathlib import Path
import sys,unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parent)]
from kaggle_trend_policy import corrected_demand,TrendDampedPolicy,HeatingDamperCurvePolicy
import run_kaggle_trend as study

class TrendTests(unittest.TestCase):
    def test_direction_and_correction_bound(self):
        self.assertEqual(corrected_demand(.02,-1.,.1,2,.15,False),0.)
        self.assertEqual(corrected_demand(-.02,1.,.1,2,.15,False),0.)
        self.assertAlmostEqual(corrected_demand(.5,100.,.1,2,.15,False),.65)
        self.assertEqual(corrected_demand(.95,1.,.1,2,.15,False),1.)
    def test_heating_only_preserves_cooling(self):
        self.assertEqual(corrected_demand(.5,.5,.1,2,.15,True),.5)
        self.assertGreater(corrected_demand(-.5,.5,.1,2,.15,True),-.5)
    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):corrected_demand(.5,float('nan'),.1,1,.15,False)
        with self.assertRaises(ValueError):TrendDampedPolicy(None,None,trend_horizon=3.)
    def instance(self):
        p=object.__new__(TrendDampedPolicy);p.trend_horizon=2.;p.trend_alpha=.5;p.trend_limit=.15;p.trend_heating_only=False
        p._trend_previous={};p._trend_rate={};p._trend_correction={};p.trend_changed_zone_steps=0
        p.ahu_controllers=[{'zones':[('z',0,{})]}];p._in_pi_window=lambda obs:bool(obs[1]);p._denormalize_zone_temp=float
        return p
    def test_causal_filter_and_no_cross_night_history(self):
        p=self.instance()
        with patch.object(HeatingDamperCurvePolicy,'get_action',return_value={}):
            p.get_action(np.array([295.,1.]));self.assertFalse(p._trend_correction)
            p.get_action(np.array([296.,1.]));self.assertEqual(p._trend_correction['z'],.5)
            p.get_action(np.array([296.,1.]));self.assertEqual(p._trend_correction['z'],.25)
            p.get_action(np.array([290.,0.]));self.assertFalse(p._trend_previous)
            p.get_action(np.array([297.,1.]));self.assertFalse(p._trend_correction)
    def test_zero_gain_leaves_action_and_demand_identical(self):
        p=self.instance();p.trend_horizon=0;p._zone_u={'z':-.3}
        action=np.array([-.7,-.5],dtype=np.float32);before=action.copy()
        with patch.object(HeatingDamperCurvePolicy,'_command_zones',return_value=None):p._command_zones(action,[('z',0,{})],None,294,297)
        np.testing.assert_array_equal(action,before);self.assertEqual(p._zone_u['z'],-.3)
    def test_demand_curve_and_integral_preserved(self):
        p=self.instance();p.zone_pi_enabled=True;p._pi_active=True;p.zone_kp=.1;p._zone_u={'z':-.5};p._zone_integral={'z':-10.};p._trend_correction={'z':.5};p.heating_damper_exponent=1.4;p.reheat_exponent=.75
        action=np.zeros(2,dtype=np.float32);zones=[('z',0,dict(supply_air_damper_percentage_command=0,reheat_valve_percentage_command=1))]
        with patch.object(HeatingDamperCurvePolicy,'_command_zones',return_value=None):p._command_zones(action,zones,None,294,297)
        self.assertAlmostEqual(p._zone_u['z'],-.4);self.assertEqual(p._zone_integral['z'],-10.)
        self.assertAlmostEqual(float(action[0]),2*.4**1.4-1,places=6)
        self.assertAlmostEqual(float(action[1]),2*.4**.75-1,places=6)
    def test_reset_clears_rate_history(self):
        p=self.instance();p._trend_previous={'z':295};p._trend_rate={'z':.5}
        with patch.object(HeatingDamperCurvePolicy,'reset',return_value=None):p.reset()
        self.assertFalse(p._trend_previous);self.assertFalse(p._trend_rate)
    def test_score_gate_requires_comfort_and_case_guard(self):
        ref=[dict(loss=.1,comfort=.02),dict(loss=.1,comfort=.02)]
        candidates=[dict(means=dict(loss=.095,comfort=.02)) for _ in range(2)]
        self.assertTrue(study.gate(candidates,ref,.02)['passed'])
        candidates[0]['means']['comfort']=.03;self.assertFalse(study.gate(candidates,ref,.02)['passed'])
        candidates[0]['means']=dict(loss=.106,comfort=.02);candidates[1]['means']['loss']=.07
        self.assertFalse(study.gate(candidates,ref,.02)['passed'])
    def test_standalone_has_no_project_import_and_all_settings_compile(self):
        import ast
        from hvaclab.pipeline_entry import register
        from hvaclab.registry import _VARIANTS
        register();p=dict(v10_parameters=_VARIANTS['damper12_mid'][1],settings=study.SETTINGS)
        for key in study.SETTINGS:
            source=study.standalone(key,p);ns={};exec(compile(source,key,'exec'),ns)
            self.assertIn('FinalPolicy',ns)
            for node in ast.walk(ast.parse(source)):
                if isinstance(node,ast.ImportFrom):self.assertFalse((node.module or '').startswith(('hvaclab','reports')))

if __name__=='__main__':unittest.main()

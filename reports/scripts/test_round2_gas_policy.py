import unittest
import numpy as np
from round2_gas_policy import make_policy
class Parent:
    def __init__(self,*args):
        self._comfort_band=(294.,297.);self.water_temp_idx=3
        self.ahu_controllers=[dict(run_discrete_idx=0,temp_idx=2,zones=[('z',0,dict(reheat_valve_percentage_command=0,supply_air_damper_percentage_command=1))])]
        self._lift_bindings=[({'min_native_value':280.,'max_native_value':300.,'min_normalized_value':-1.,'max_normalized_value':1.},)]
        self.reset()
    def reset(self):pass
    def _denormalize_zone_temp(self,x):return float(x)
    def _get_hour_and_day(self,obs):return 1.,0
    def _steps_until_window(self,*a):return 80
    def native(self,n,x):return 290+10*x
    def get_action(self,obs):return dict(continuous_action=np.array([0.,.6,0.,.8],dtype=np.float32),discrete_action=np.array([1,1]))
class Tests(unittest.TestCase):
    def test_disabled_exact(self):
        p=make_policy(Parent)({},None,'V12');a=p.get_action(np.array([295.]));b=Parent().get_action(None)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    def test_warm_heating_changes_all_three(self):
        p=make_policy(Parent)({},None);obs=np.array([295.]);a=p.get_action(obs)
        self.assertLess(a['continuous_action'][1],.6);self.assertLess(a['continuous_action'][3],.8);self.assertGreater(a['continuous_action'][2],0);self.assertEqual(obs[0],295.)
    def test_cold_veto_flow_and_water(self):
        p=make_policy(Parent)({},None);a=p.get_action(np.array([293.]));self.assertAlmostEqual(float(a['continuous_action'][1]),.6,places=6);self.assertAlmostEqual(float(a['continuous_action'][3]),.8,places=6)
    def test_reset_removes_learning(self):
        p=make_policy(Parent)({},None);p.get_action(np.array([295.]));p.get_action(np.array([295.1]));self.assertTrue(p._gas_rates);p.reset();self.assertEqual(p._gas_rates,{});self.assertEqual(p.prestart_hours,1.)
    def test_recovery_vetoes_energy_overrides(self):
        p=make_policy(Parent)({},None);p._steps_until_window=lambda *args:12
        got=p.get_action(np.array([295.]));ref=Parent().get_action(None)
        for k in got:np.testing.assert_array_equal(got[k],ref[k])
    def test_causal_prestart_is_bounded(self):
        p=make_policy(Parent)({},None);p.get_action(np.array([290.]));self.assertEqual(p.prestart_hours,3.)
        p.get_action(np.array([295.]));self.assertEqual(p.prestart_hours,1.)
if __name__=='__main__':unittest.main()

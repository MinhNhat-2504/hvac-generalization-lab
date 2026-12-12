import unittest
import numpy as np
from round2_energy_policy import make_policy

class Parent:
    def __init__(self,meta,spec):
        self.occupancy_idx=0;self.comfort_now_idx=1;self._comfort_band=(294.,297.);self.water_discrete_idx=1;self.water_pressure_idx=2;self.water_temp_idx=3
        self.ahu_controllers=[dict(run_discrete_idx=0,zone_obs_indices=[3],zones=[('VAV_1',3,dict(reheat_valve_percentage_command=0))])];self.reset()
    def reset(self):self.parent_steps=0
    def _get_hour_and_day(self,obs):return int(obs[2]),0
    def _steps_until_window(self,h,d):return max(0,(9-h)*12)
    def _denormalize_zone_temp(self,x):return float(x)
    def get_action(self,obs):self.parent_steps+=1;return dict(continuous_action=np.array([-.5,0.,1.,1.],dtype=np.float32),discrete_action=np.array([1,1]))

class EnergyTests(unittest.TestCase):
    def make(self,arm):return make_policy(Parent)({},None,arm)
    def test_occupied_and_prestart_exact_parent(self):
        for obs in (np.array([1,0,1,295.]),np.array([0,1,1,295.]),np.array([0,0,8,295.])):
            p=self.make('combined');got=p.get_action(obs);ref=Parent({},None).get_action(obs)
            for k in got:np.testing.assert_array_equal(got[k],ref[k])
    def test_empty_rest_and_water_cutoff(self):
        p=self.make('combined');a=p.get_action(np.array([0,0,1,295.]));self.assertEqual(a['discrete_action'].tolist(),[0,0]);self.assertEqual(a['continuous_action'][0],-1.);self.assertEqual(p.changed_steps,1)
    def test_demand_prevents_pump_cutoff_and_reset_is_clean(self):
        p=self.make('pump');a=p.get_action(np.array([0,0,1,295.]));self.assertEqual(a['discrete_action'][-1],1)
        p=self.make('combined');a=p.get_action(np.array([0,0,1,290.]));self.assertEqual(a['discrete_action'].tolist(),[1,1]);p.get_action(np.array([0,0,1,295.]));p.reset();self.assertEqual(p.changed_steps,0);self.assertEqual(p.parent_steps,0)
    def test_disabled_parity_and_no_observation_mutation(self):
        obs=np.array([0,0,1,295.]);saved=obs.copy();p=self.make('V12');a=p.get_action(obs);ref=Parent({},None).get_action(obs)
        for k in a:np.testing.assert_array_equal(a[k],ref[k])
        np.testing.assert_array_equal(obs,saved)
if __name__=='__main__':unittest.main()

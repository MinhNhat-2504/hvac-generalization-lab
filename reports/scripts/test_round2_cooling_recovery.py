import unittest
import numpy as np
import energy_campaign_worker as b
from test_round2_state_machine_v2 import Tests as Fixtures
from test_round2_state_machine import Parent
class P(Parent):
 def _in_pi_window(self,o):return bool(o[1])
 def _target_band(self,o):return self._comfort_band
class Tests(unittest.TestCase):
 def p(self,name='joint'):
  spec=Fixtures().p().spec;m=b.load('backup_'+name,b.REPO/f'experiments/round2/cooling_recovery_backup_20261205/models/{name}.py');return m.make_policy(P)({},spec)
 def test_cooling_detector_rejects_cold_and_inside(self):
  p=self.p();self.assertTrue(p.cooling_dominant(np.array([0,0,5,300.])));self.assertFalse(p.cooling_dominant(np.array([0,0,5,290.])));self.assertFalse(p.cooling_dominant(np.array([0,0,5,295.])))
 def test_lead_only_starts_earlier_for_cooling(self):
  p=self.p('lead_only');p.get_action(np.array([0,0,5,300.]));self.assertEqual(p.mode,'RECOVERY');self.assertEqual(p.recovery._comfort_band,(294.,297.))
  q=self.p('target_only');q.get_action(np.array([0,0,5,300.]));self.assertEqual(q.mode,'OFF')
 def test_target_narrows_upper_only(self):
  p=self.p('target_only');p.get_action(np.array([0,0,7,300.]));self.assertEqual(p.recovery._comfort_band,(294.,296.5))
 def test_carry_restores_goal_without_new_core(self):
  p=self.p();p.get_action(np.array([0,0,5,300.]));old=p.recovery;p.get_action(np.array([0,0,5,295.]));self.assertEqual(p.mode,'RECOVERY');p.get_action(np.array([1,1,9,295.]));self.assertIs(p.core,old);self.assertEqual(p.core._comfort_band,(294.,297.));self.assertFalse(p.cooling_recovery)
 def test_heat_does_not_start_earlier_and_reset_clears(self):
  p=self.p();p.get_action(np.array([0,0,5,290.]));self.assertEqual(p.mode,'OFF');p.get_action(np.array([0,0,7,300.]));p.reset();self.assertFalse(p.cooling_recovery);self.assertEqual(p.recovery_diagnostics,[])
if __name__=='__main__':unittest.main()

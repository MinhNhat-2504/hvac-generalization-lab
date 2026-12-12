import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,'reports/scripts')
import energy_campaign_worker as b
from test_round2_state_machine_v2 import Tests as BaseTests
from test_round2_state_machine import Parent
class P(Parent):
 def _in_pi_window(self,obs):return bool(obs[1])
 def _target_band(self,obs):return self._comfort_band
class Tests(BaseTests):
 def test_continuity(self):
  for arm in ('A','B','C'):
   m=b.load('arm'+arm,b.REPO/f'experiments/round2/morning_abc_20261205/models/arm_{arm}.py');spec=self.p().spec;p=m.make_policy(P)({},spec)
   p.get_action(np.array([0,0,7,290.]));old=p.recovery;n=old.parent_steps;p.get_action(np.array([1,1,9,295.]))
   if arm in ('A','C'):self.assertIs(p.core,old);self.assertEqual(p.core.parent_steps,n+1);self.assertTrue(p.core._in_pi_window(np.array([1,1,9,295.])));self.assertFalse(p.core._in_pi_window(np.array([0,0,9,295.])))
   else:self.assertIsNot(p.core,old)
   p.reset();self.assertIsNot(p.core,old)
 def test_shallow_trigger(self):
  for arm in ('A','B','C'):
   m=b.load('trigger'+arm,b.REPO/f'experiments/round2/morning_abc_20261205/models/arm_{arm}.py');p=m.make_policy(P)({},self.p().spec);a=p.get_action(np.array([0,0,1,290.]))
   self.assertEqual(bool(a['discrete_action'][0]),arm in ('B','C'))
if __name__=='__main__':unittest.main()

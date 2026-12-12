import unittest
from types import SimpleNamespace
import numpy as np
from round2_state_machine_v2 import make_policy
from test_round2_state_machine import Parent
class Tests(unittest.TestCase):
    def p(self,arm='combined'):
        spec={k:SimpleNamespace(shape=(4 if k=='continuous_action' else 2,),dtype=np.float32 if k=='continuous_action' else np.int64) for k in ('continuous_action','discrete_action')}
        return make_policy(Parent)({},spec,arm)
    def test_disabled_parity(self):
        p=self.p('V12');obs=np.array([0,0,1,295.]);a=p.get_action(obs);ref=Parent({},None).get_action(obs)
        for k in a:np.testing.assert_array_equal(a[k],ref[k])
    def test_off_core_untouched(self):
        p=self.p();a=p.get_action(np.array([0,0,1,295.]));self.assertFalse(a['discrete_action'].any());self.assertEqual(p.core.parent_steps,0)
    def test_recovery_separate_goal_core(self):
        p=self.p();p.get_action(np.array([0,0,7,290.]));self.assertEqual(p.mode,'RECOVERY');self.assertIsNot(p.recovery,p.core);self.assertEqual(p.recovery.parent_steps,1);self.assertEqual(p.core.parent_steps,0)
    def test_late_arrival_increases_next_lead(self):
        p=self.p();p.get_action(np.array([0,0,7,290.]));old=p.lead_steps;p.get_action(np.array([1,1,9,290.]));self.assertEqual(p.lead_steps,old+6);self.assertEqual(p.core.parent_steps,1)
    def test_safety_minimum_twelve_actual_steps(self):
        p=self.p();p.get_action(np.array([0,0,1,288.]))
        for _ in range(11):self.assertEqual(p.get_action(np.array([0,0,1,295.]))['discrete_action'][0],1)
        self.assertEqual(p.get_action(np.array([0,0,1,295.]))['discrete_action'][0],0)
    def test_reset_clean(self):
        p=self.p();p.get_action(np.array([0,0,1,288.]));p.reset();self.assertFalse(p.safety);self.assertEqual(p.lead_steps,36)
if __name__=='__main__':unittest.main()

import unittest
from types import SimpleNamespace
import numpy as np
import round2_state_machine_v3 as v3
import round2_state_machine_v3_fallback as vf
from test_round2_state_machine import Parent
class Tests(unittest.TestCase):
 def p(self,module=v3,parent=Parent,arm='combined'):
  spec={k:SimpleNamespace(shape=(4 if k=='continuous_action' else 2,),dtype=np.float32 if k=='continuous_action' else np.int64) for k in ('continuous_action','discrete_action')}
  return module.make_policy(parent)({},spec,arm)
 def test_disabled_parity(self):
  for m in (v3,vf):
   p=self.p(m,arm='V12');o=np.array([0,0,1,295.]);a=p.get_action(o);b=Parent({},None).get_action(o)
   for k in a:np.testing.assert_array_equal(a[k],b[k])
 def test_recovery_goal_and_pressure_not_overridden(self):
  class P(Parent):
   def __init__(self,*a):super().__init__(*a);self.ahu_controllers[0]['pressure_idx']=2
  p=self.p(parent=P);a=p.get_action(np.array([0,0,7,290.]))
  self.assertEqual(p.recovery._comfort_band,(294.,295.));self.assertEqual(a['continuous_action'][2],1.);self.assertEqual(p.core.parent_steps,0)
  q=self.p(parent=P);a=q.get_action(np.array([0,0,1,288.]));self.assertEqual(a['continuous_action'][2],-1.)
 def test_readiness_requires_three_and_break_resets(self):
  p=self.p()
  for _ in range(2):p.get_action(np.array([0,0,7,295.]));self.assertIsNone(p.ready_step)
  p.get_action(np.array([0,0,7,295.]));self.assertIsNotNone(p.ready_step)
  p.get_action(np.array([0,0,7,290.]));self.assertIsNone(p.ready_step)
 def test_q90_not_single_worst_zone(self):
  p=self.p();p.temperatures=lambda o:np.array([295.]*19+[290.])
  self.assertEqual(p.recovery_gap(None),0.)
 def test_cap_does_not_automatically_reduce(self):
  p=self.p();p.lead_steps=60;o=np.array([0,0,7,290.]);p.recovery_history=[(5.-i*.1,True) for i in range(12)]
  p.update_lead(o);self.assertEqual(p.lead_steps,60)
  p.recovery_history=[(5.,True)]*12;p.update_lead(o);self.assertEqual(p.lead_steps,60)
  p.update_lead(o);self.assertEqual(p.lead_steps,57)
 def test_fallback_only_closed_window_and_isolated_core(self):
  p=self.p(vf)
  for _ in range(48):p.get_action(np.array([0,0,1,288.]))
  self.assertFalse(p.tracker.fallback);p.get_action(np.array([0,0,6,295.]))
  self.assertTrue(p.tracker.fallback);self.assertIsNot(p.core,p.fallback_core);self.assertEqual(p.core.parent_steps,0)
  p.reset();self.assertFalse(p.tracker.fallback);self.assertIsNone(p.fallback_core)
 def test_occupied_same_as_fresh_v12(self):
  for m in (v3,vf):
   p=self.p(m);p.get_action(np.array([0,0,7,290.]));o=np.array([1,1,9,295.]);a=p.get_action(o);b=Parent({},None).get_action(o)
   for k in a:np.testing.assert_array_equal(a[k],b[k])
if __name__=='__main__':unittest.main()

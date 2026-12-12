import unittest
from types import SimpleNamespace
import numpy as np
from test_round2_energy_policy import Parent as Base
from round2_state_machine import make_policy
class Parent(Base):
    def __init__(self,*a):
        super().__init__(*a);self.ahu_controllers[0].update(ahu_id='a',temp_idx=1,pressure_idx=None)
class Tests(unittest.TestCase):
    def p(self,arm='combined'):
        spec={k:SimpleNamespace(shape=(4 if k=='continuous_action' else 2,),dtype=np.float32 if k=='continuous_action' else np.int64) for k in ('continuous_action','discrete_action')}
        return make_policy(Parent)({},spec,arm)
    def test_off_never_calls_core(self):
        p=self.p();a=p.get_action(np.array([0,0,1,295.]));self.assertEqual(p.core.parent_steps,0);self.assertFalse(a['discrete_action'].any())
    def test_fresh_core_on_occupied_entry(self):
        p=self.p();o=np.array([1,1,10,295.]);p.get_action(o);first=p.core;p.get_action(np.array([0,0,1,295.]));p.get_action(o);self.assertIsNot(p.core,first);self.assertEqual(p.core.parent_steps,1)
    def test_retain_ablation(self):
        p=self.p('retain');o=np.array([1,1,10,295.]);p.get_action(o);p.get_action(np.array([0,0,1,295.]));p.get_action(o);self.assertEqual(p.core.parent_steps,2)
    def test_recovery_uses_own_controller(self):
        p=self.p();p.get_action(np.array([0,0,8,290.]));self.assertEqual(p.mode,'RECOVERY');self.assertEqual(p.core.parent_steps,0)
    def test_safety_latches_and_reset(self):
        p=self.p();p.get_action(np.array([0,0,1,288.]));self.assertTrue(p.safety['a']);p.get_action(np.array([0,0,1,295.]));self.assertTrue(p.safety['a']);p.reset();self.assertEqual(p.safety,{})
if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from round2_climate_setback import make_policy
from test_round2_energy_policy import Parent as OldParent
class Parent(OldParent):
    def __init__(self,*args):
        super().__init__(*args);self.ahu_controllers[0]['oat_idx']=4
class Tests(unittest.TestCase):
    def make(self,arm='combined'):return make_policy(Parent)({},None,arm)
    def obs(self,oat=295.,temp=295.,people=0,mode=0,hour=1):return np.array([people,mode,hour,temp,oat])
    def test_disabled_parity(self):
        p=self.make('V12');o=self.obs();a=p.get_action(o);b=Parent({},None).get_action(o)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    def test_warm_observed_history_required(self):
        p=self.make();o=self.obs()
        for _ in range(23):self.assertEqual(p.get_action(o)['discrete_action'][0],1)
        self.assertEqual(p.get_action(o)['discrete_action'][0],0)
    def test_cold_occupied_prestart_veto(self):
        for o in [self.obs(oat=280.),self.obs(people=1),self.obs(mode=1),self.obs(hour=8),self.obs(temp=294.)]:
            p=self.make()
            for _ in range(30):a=p.get_action(o)
            self.assertEqual(a['discrete_action'][0],1)
    def test_reset(self):
        p=self.make()
        for _ in range(30):p.get_action(self.obs())
        p.reset();self.assertEqual(len(p.history),0);self.assertEqual(p.changed_steps,0)
    def test_invalid_oat_clears_history(self):
        p=self.make()
        for _ in range(30):p.get_action(self.obs())
        p.get_action(self.obs(oat=np.nan));self.assertEqual(len(p.history),0)
if __name__=='__main__':unittest.main()

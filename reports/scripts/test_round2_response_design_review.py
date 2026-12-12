import unittest
import numpy as np
from round2_response_design_review import heat_bank,thresholds,input_support
from round2_online_reheat import SHAPES

class DesignTests(unittest.TestCase):
    def test_zero_flow_and_equal_candidate(self):
        raw=np.tile([0.,.3,290.,330.,20.],(3,1));np.testing.assert_array_equal(heat_bank(raw,np.array([0.,.3,1.])),0.)
        raw[:,0]=.1;v=raw[:,1];np.testing.assert_array_equal(heat_bank(raw,v)-heat_bank(raw,v),0.)
    def test_original_family_can_have_one_sided_plateau(self):
        raw=np.tile([.0632455532,.08483884,292.6916809,327.4237671,20.],(3,1));v=np.array([.08483884,.09483884,.03483884]);heat=heat_bank(raw,v)
        # Existing alpha=.1/cap308.15 family, without fitting anything.
        j=SHAPES.index((.1,308.15));self.assertAlmostEqual(heat[1,j]-heat[0,j],0.)
        self.assertLess(heat[2,j]-heat[0,j],0.)
        self.assertTrue(.03483884<thresholds(raw)[0,j]<.08483884)
    def test_constant_history_has_no_excitation(self):
        a=np.tile([0.,.1,.2,290.,330.,20.,294.,0.,0.,1.,1.],(37,1));a[:,0]=np.arange(37);s=input_support(a)
        self.assertEqual(s['residual_rank'],0);self.assertTrue(all(v is None for v in s['residual_energy_fraction']))
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):heat_bank(np.zeros((2,5)),np.array([1.,2.]))
        with self.assertRaises(ValueError):input_support(np.zeros((36,11)))

if __name__=='__main__':unittest.main()

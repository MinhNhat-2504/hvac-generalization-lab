import unittest
import numpy as np
from analyze_round2_weight_lag import error_parts,adaptation


class DiagnosticTests(unittest.TestCase):
    def test_cancellation_not_selection_regret(self):
        components=np.array([[[1.,-1.,2.]]]);weights=np.array([[[.5,.5,0.]]])
        e,m,o,g,c=error_parts(components,weights,np.zeros((1,1)))
        self.assertEqual(m.item(),0);self.assertEqual(g.item(),0);self.assertEqual(c.item(),1)

    def test_same_side_closure(self):
        components=np.array([[[1.,2.,3.]]]);weights=np.array([[[.2,.5,.3]]])
        _,m,o,g,c=error_parts(components,weights,np.zeros((1,1)))
        self.assertAlmostEqual(c.item(),0);self.assertAlmostEqual((m-o).item(),g.item())

    def test_first_match_and_censor_are_distinct(self):
        errors=np.tile([1.,2.,3.],(14,2,1));errors[7:]=[2.,1.,3.]
        weights=np.tile([1.,0.,0.],(14,2,1));weights[10:,0]=[0.,1.,0.]
        d=adaptation(weights,errors,7)
        self.assertEqual(d['changed_unique_winner'],2)
        self.assertEqual(d['first_top_match_counts'][3],1)
        self.assertEqual(d['no_top_match_within_window'],1)


if __name__=='__main__':unittest.main()

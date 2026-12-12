import unittest
import numpy as np
from round2_group_readout import group_readout


class ReadoutTests(unittest.TestCase):
    def test_group_mass_and_member_ratios(self):
        r=group_readout([0,2,10],[.25,.25,.5],np.array([0,0,1]),5.5)
        np.testing.assert_allclose(r['weights'],[1/6,1/6,2/3]);self.assertAlmostEqual(r['prediction'],7.)
        self.assertGreater(r['within_variance'],0)
        self.assertAlmostEqual(r['total_variance'],r['within_variance']+r['between_variance'])

    def test_duplicate_expert_does_not_duplicate_group_prior(self):
        a=group_readout([0,10],[.5,.5],np.array([0,1]),5.)
        b=group_readout([0,0,10],np.ones(3)/3,np.array([0,0,1]),10/3)
        self.assertAlmostEqual(a['prediction'],b['prediction'])

    def test_disabled_or_unresolved_returns_old_exactly(self):
        for ids,enabled in ((np.array([0,0]),False),(np.array([-1,0]),True)):
            r=group_readout([1,3],[.4,.6],ids,2.3456789012345,enabled)
            self.assertEqual(r['prediction'],2.3456789012345);np.testing.assert_array_equal(r['weights'],[.4,.6])

    def test_singletons_have_exact_old_readout_parity(self):
        r=group_readout([1,3],[.4,.6],np.array([0,1]),2.200000000000001)
        self.assertEqual(r['prediction'],2.200000000000001)

    def test_inputs_are_not_mutated_and_no_state_or_labels(self):
        p=np.array([1.,3.]);w=np.array([.4,.6]);g=np.array([0,0]);r=group_readout(p,w,g,2.2)
        np.testing.assert_array_equal(p,[1,3]);np.testing.assert_array_equal(w,[.4,.6]);np.testing.assert_array_equal(g,[0,0])
        self.assertIsNot(r['weights'],w)

    def test_bad_weights_and_groups_rejected(self):
        with self.assertRaises(ValueError):group_readout([1,2],[.4,.4],np.array([0,1]),1.)
        with self.assertRaises(ValueError):group_readout([1,2],[.4,.6],np.array([0.,1.]),1.)
        with self.assertRaises(ValueError):group_readout([np.nan,2],[.4,.6],np.array([0,1]),1.)


if __name__=='__main__':unittest.main()

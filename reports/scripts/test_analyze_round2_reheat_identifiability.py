import unittest
import numpy as np
from analyze_round2_reheat_identifiability import weight_diagnostic,residual_variation


class IdentifiabilityTests(unittest.TestCase):
    def test_equal_losses_are_not_identified_threshold(self):
        r=weight_diagnostic(np.zeros((2,21)))
        self.assertAlmostEqual(r['effective_hypotheses']['mean'],21.)
        self.assertAlmostEqual(r['maximum_weight']['mean'],1/21)

    def test_resolved_score_and_bad_input(self):
        x=np.ones((1,21));x[0,0]=0
        self.assertAlmostEqual(weight_diagnostic(x)['effective_hypotheses']['mean'],1.)
        with self.assertRaises(ValueError):weight_diagnostic(np.full((2,21),np.nan))

    def test_perfect_covariation_leaves_no_independent_variation(self):
        x=np.arange(100,dtype=float)
        r=residual_variation(3*x,np.column_stack([x,2*x]))
        self.assertLess(r['residual_energy_fraction'],1e-20);self.assertEqual(r['nuisance_rank'],1)

    def test_orthogonal_variation_and_zero_support(self):
        x=np.tile([-1.,1.],50);y=np.repeat([-1.,1.],50)
        self.assertAlmostEqual(residual_variation(y,x[:,None])['residual_energy_fraction'],1.)
        self.assertEqual(residual_variation(np.zeros(100),x[:,None])['status'],'no_proxy_variation')
        self.assertEqual(residual_variation(x[:10],x[:10,None])['status'],'insufficient_rows')


if __name__=='__main__':unittest.main()

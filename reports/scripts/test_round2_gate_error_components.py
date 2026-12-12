import unittest
import numpy as np
from round2_gate_error_components import account,classify,row_weights

class ComponentsTests(unittest.TestCase):
    def test_cells_and_additive_identity_unequal_buildings(self):
        # First building: one TP; second: FN, FP, TN. Pooled mean is wrong here.
        y=np.array([2.,3.,0.,0.]);amp=np.array([5.,7.,4.,8.]);p=np.array([.9,.1,.9,.1])
        r=account(y,amp,p,np.array(['a','b','c','d']),np.array(['A','B','B','B']))
        self.assertAlmostEqual(r['totals_K']['primary'],(3.+(3.+4.+0.)/3)/2)
        self.assertEqual(r['dose_counts'],dict(tp=1,fn=1,fp=1,tn=1))
        self.assertEqual(r['delta_primary_minus_zero_K']['fn'],0.)
        self.assertEqual(r['delta_primary_minus_zero_K']['tn'],0.)

    def test_future_gate_can_worsen_error_when_missed_amplitude_is_bad(self):
        r=account(np.array([1.]),np.array([10.]),np.array([0.]),np.array(['a']),np.array(['A']))
        self.assertEqual(r['totals_K']['primary'],1.)
        self.assertEqual(r['totals_K']['oracle_gate'],9.)

    def test_active_label_is_per_dose_not_per_horizon(self):
        active,p,c=classify(np.array([0.,.2]),np.array([.1,.1]),np.array(['a','a']))
        np.testing.assert_array_equal(active,[True,True]);np.testing.assert_array_equal(c,['fn','fn'])
        with self.assertRaises(ValueError):classify(np.array([0.,.2]),np.array([.1,.9]),np.array(['a','a']))

    def test_checkpoint_weights_do_not_multiply_large_dose_sets(self):
        np.testing.assert_allclose(row_weights(['A','A','A'],['a','a','b']),[.25,.25,.5])

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from diagnose_round2_gate_support import outside,state_nearest,calibration_distances

class SupportTests(unittest.TestCase):
    def test_ranges_include_boundaries_and_detect_constant_shift(self):
        train=np.array([[0.,20.],[1.,20.]])
        np.testing.assert_array_equal(outside(np.array([1.,20.]),train),[0,0]);np.testing.assert_array_equal(outside(np.array([2.,21.]),train),[1,1])
    def test_neighbors_are_distinct_states_not_repeated_doses(self):
        z=np.array([[0.],[.01],[2.]]);r=state_nearest(z,np.array([0.]),np.array(['a','a','b']))
        self.assertEqual([s['state'] for s in r],['a','b']);self.assertEqual(r[0]['index'],0)
    def test_reference_excludes_same_checkpoint(self):
        z=np.array([[0.],[0.],[2.]]);np.testing.assert_array_equal(calibration_distances(z,np.array(['a','a','b'])),[2.,2.,2.])

if __name__=='__main__':unittest.main()

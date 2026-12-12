import unittest
import numpy as np
from run_round2_hybrid_active_branches import checkpoint


class ActivationTests(unittest.TestCase):
    def test_checkpoint_requires_received_occupancy_and_steady_fan(self):
        index=np.array([863,864,865,866]);occupied=np.array([True,False,True,True]);fan=np.array([[2],[2],[1],[2]])
        self.assertEqual(checkpoint(index,occupied,fan),866)

    def test_missing_activation_is_not_treated_as_a_pass(self):
        with self.assertRaises(ValueError):checkpoint(np.array([864]),np.array([False]),np.array([[2]]))


if __name__=='__main__':unittest.main()

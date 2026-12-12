import unittest
import numpy as np
from round2_reheat_ladder import BRANCHES,FRACTIONS,candidate_window,select_region,ladder_action


class LadderTests(unittest.TestCase):
    def test_only_target_valve_changes_and_reference_has_no_alias(self):
        original=dict(continuous_action=np.array([.2,.4,-.6],dtype=np.float32),discrete_action=np.array([1,1]))
        for name in BRANCHES:
            action,fraction,delta=ladder_action(original,1,name)
            np.testing.assert_array_equal(action['continuous_action'][[0,2]],original['continuous_action'][[0,2]])
            np.testing.assert_array_equal(action['discrete_action'],original['discrete_action'])
            self.assertFalse(np.shares_memory(action['continuous_action'],original['continuous_action']))
            self.assertAlmostEqual(delta,fraction-.7,places=7)
            if name in FRACTIONS:self.assertAlmostEqual(fraction,FRACTIONS[name],places=7)
            else:np.testing.assert_array_equal(action['continuous_action'],original['continuous_action'])

    def test_selection_uses_only_public_eligibility_and_numeric_order(self):
        raw=np.array([[1,.3,290,310,1],[1,.5,290,310,1],[0,.9,290,310,1]])
        self.assertEqual(select_region(raw,True,['VAV_10','VAV_2','VAV_1']),1)
        self.assertIsNone(select_region(raw,False,['VAV_10','VAV_2','VAV_1']))
        raw[:,:2]=0;self.assertIsNone(select_region(raw,True,['VAV_10','VAV_2','VAV_1']))

    def test_absent_support_and_window_endpoints_not_replaced(self):
        self.assertEqual(candidate_window(432,0),['unoccupied']);self.assertEqual(candidate_window(863,0),['unoccupied'])
        self.assertEqual(candidate_window(864,0),[]);self.assertEqual(candidate_window(864,1),['arrival']);self.assertEqual(candidate_window(882,1),[])

    def test_nonnumeric_nonfinite_input_rejected(self):
        with self.assertRaises(ValueError):select_region(np.full((1,5),np.nan),True,['VAV_1'])
        with self.assertRaises(ValueError):ladder_action(dict(continuous_action=np.zeros(1)),0,'unknown')


if __name__=='__main__':unittest.main()

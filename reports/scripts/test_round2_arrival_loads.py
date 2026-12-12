import unittest
from types import SimpleNamespace
import numpy as np
from round2_arrival_loads import hold_loads,contrasts


class LoadTests(unittest.TestCase):
    def test_background_intervention_does_not_edit_comfort_or_occupancy(self):
        token=object();s=SimpleNamespace(_internal_gain_w_per_m2=10.,_internal_gain_standby_fraction=.2,_occupant_sensible_heat_w=70.,occupancy=token,comfort=True)
        hold_loads(s,background=True)
        self.assertEqual((s._internal_gain_w_per_m2,s._internal_gain_standby_fraction,s._occupant_sensible_heat_w),(2.,1.,70.))
        self.assertIs(s.occupancy,token);self.assertTrue(s.comfort)

    def test_people_intervention_changes_only_heat(self):
        s=SimpleNamespace(_internal_gain_w_per_m2=10.,_internal_gain_standby_fraction=.2,_occupant_sensible_heat_w=70.)
        hold_loads(s,people=True)
        self.assertEqual((s._internal_gain_w_per_m2,s._internal_gain_standby_fraction,s._occupant_sensible_heat_w),(10.,.2,0.))

    def test_additive_and_interacting_decomposition(self):
        q=contrasts(dict(control=[8.],background_held=[3.],people_held=[5.],both_held=[1.]))
        np.testing.assert_array_equal(q['interaction'],[1.])
        np.testing.assert_array_equal(q['symmetric_background'],[4.5])
        np.testing.assert_array_equal(q['symmetric_people'],[2.5])

    def test_bad_paths_rejected(self):
        with self.assertRaises(ValueError):contrasts(dict(control=[1.],background_held=[float('nan')],people_held=[1.],both_held=[1.]))


if __name__=='__main__':unittest.main()

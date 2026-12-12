import unittest
import numpy as np
from round2_hot_room_flow import hot_multipliers,make_feedback_class
from test_round2_held_feedback import FakeParent


class PublicParent(FakeParent):
    occupancy_idx=6
    def _in_pi_window(self,obs):return bool(obs[7])


class HotRoomFlowTest(unittest.TestCase):
    def policy(self,mode):
        p=make_feedback_class(PublicParent)();p.configure_feedback(mode);return p

    def test_only_above_band_nonrapid_cooling_gets_more_flow(self):
        np.testing.assert_allclose(hot_multipliers([293,296,298,298],[293,296,298,298.2],297),[1,1,1.15,1])

    def test_disabled_parity(self):
        p=self.policy('disabled');ref=PublicParent();obs=np.array([298,296,2,.5,2,2,1,1])
        for _ in range(3):
            a,b=p.get_action(obs),ref.get_action(obs)
            for key in a:np.testing.assert_array_equal(a[key],b[key])

    def test_occupancy_gate_and_sat_unchanged(self):
        p=self.policy('occupied_hot');obs=np.array([298,296,2,.5,2,2,0,1])
        p.get_action(obs);p.get_action(obs)
        self.assertEqual(p.feedback_changes,0)
        obs[6]=1;a=p.get_action(obs)
        self.assertEqual(p.feedback_changes,1)
        self.assertEqual(a['continuous_action'][0],-.5)
        self.assertTrue(np.all(np.abs(a['continuous_action'])<=1))

    def test_prestart_mode_can_activate_before_occupancy(self):
        p=self.policy('prestart_hot');obs=np.array([298,296,2,.5,2,2,0,1])
        p.get_action(obs);p.get_action(obs)
        self.assertEqual(p.feedback_changes,1)

    def test_capacity_veto(self):
        p=self.policy('prestart_hot');obs=np.array([298,296,.02,.9,2,2,1,1])
        p.get_action(obs);a=p.get_action(obs)
        self.assertEqual(p.feedback_changes,0)
        self.assertEqual(p.feedback_vetoes,1)
        np.testing.assert_array_equal(a['continuous_action'],p.last_parent_action['continuous_action'])


if __name__=='__main__':unittest.main()

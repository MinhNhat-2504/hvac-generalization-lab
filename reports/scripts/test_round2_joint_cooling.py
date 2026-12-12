import unittest
import numpy as np
from round2_joint_cooling import cooling_targets,make_feedback_class
from test_round2_held_feedback import FakeParent


class PublicParent(FakeParent):
    occupancy_idx=6
    def __init__(self):
        super().__init__();self.ahu_controllers[0].update(ahu_id='a1',oat_idx=8)
    def _in_pi_window(self,obs):return bool(obs[7])
    def reset(self):self.__init__()


class JointCoolingTests(unittest.TestCase):
    def policy(self,mode):
        p=make_feedback_class(PublicParent)();p.configure_feedback(mode);return p
    def obs(self):return np.array([298.,293.8,2.,.5,2.,2.,1.,1.,305.])

    def test_targets_and_memory_are_separate(self):
        planning,base,target,hot=cooling_targets([298,293.8],[298,293.8],[1,1],290,294,297)
        np.testing.assert_array_equal(hot,[True,False]);np.testing.assert_allclose(target,[8.8,3.8])
        _,_,memory,_=cooling_targets([298,293.8],[298,293.8],[1,1],290,294,297,[12,100])
        np.testing.assert_allclose(memory,[11.4,3.8])

    def test_disabled_exact_parent_and_hold(self):
        p=self.policy('disabled');base=PublicParent()
        for _ in range(3):
            a,b=p.get_action(self.obs()),base.get_action(self.obs())
            for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(p._hold_left,base._hold_left)

    def test_joint_command_preserves_nonhot_cooling_proxy(self):
        p=self.policy('joint_now');a=p.get_action(self.obs())
        self.assertEqual(p.feedback_changes,1);r=p.joint_reports[-1]
        self.assertGreater(r['selected_proxy'][0],r['base_proxy'][0])
        self.assertAlmostEqual(r['selected_proxy'][1],r['base_proxy'][1],places=6)
        # Reconstruct delivery independently from the returned actuator command,
        # rather than trusting the guard's own diagnostic ledger.
        actual_pressure=p.native_pressure(0,float(a['continuous_action'][1]))
        actual_supply=p.native(p.norm,float(a['continuous_action'][0]))
        q=2*(a['continuous_action'][[3,5]].astype(float)+1)/2*np.sqrt(actual_pressure/2000)
        base_q=2*.5*np.sqrt(1000/2000)
        self.assertAlmostEqual(q[1]*(293.8-actual_supply),base_q*(293.8-290),places=6)
        self.assertGreaterEqual(q[0]*(298-actual_supply),1.1*base_q*(298-290)*(1-1e-6))
        self.assertLess(r['selected_sat_K'],r['base_sat_K'])
        self.assertTrue(np.all(np.abs(a['continuous_action'])<=1))
        np.testing.assert_array_equal(a['discrete_action'],p.last_parent_action['discrete_action'])
        np.testing.assert_array_equal(a['continuous_action'][[2,4,6]],p.last_parent_action['continuous_action'][[2,4,6]])

    def test_capacity_veto_whole_correction(self):
        p=self.policy('joint_memory');obs=self.obs();obs[2]=.02;obs[3]=.9
        a=p.get_action(obs);self.assertEqual(p.feedback_changes,0);self.assertEqual(p.feedback_vetoes,1)
        np.testing.assert_array_equal(a['continuous_action'],p.last_parent_action['continuous_action'])

    def test_outside_phase_clears_memory(self):
        p=self.policy('joint_memory');p.get_action(self.obs());self.assertTrue(p.joint_memory)
        obs=self.obs();obs[6:8]=0;a=p.get_action(obs)
        self.assertFalse(p.joint_memory)
        np.testing.assert_array_equal(a['continuous_action'],p.last_parent_action['continuous_action'])

    def test_reset_clears_local_memory(self):
        p=self.policy('joint_memory');p.get_action(self.obs());p.reset()
        self.assertEqual(p.feedback_mode,'joint_memory');self.assertFalse(p.joint_memory);self.assertFalse(p.joint_previous);self.assertEqual(p.feedback_changes,0)

    def test_cold_outside_air_excludes_sat_sensor_proxy(self):
        p=self.policy('joint_now');obs=self.obs();obs[8]=285.
        a=p.get_action(obs);self.assertEqual(p.feedback_changes,0)
        np.testing.assert_array_equal(a['continuous_action'],p.last_parent_action['continuous_action'])


if __name__=='__main__':unittest.main()

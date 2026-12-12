import unittest
import numpy as np
from round2_held_feedback import room_feedback,make_feedback_class


class FakeParent:
    def __init__(self):
        self._hold_left=[5];self._comfort_band=(294.,297.)
        self.damper_floor=.1;self.pressure_floor_pa=200.;self.flow_design_pressure_pa=2000.;self.target_opening=.9
        self.norm=dict(min_native_value=285.,max_native_value=305.,min_normalized_value=-1.,max_normalized_value=1.)
        self._pressure_norms=[dict(self.norm,min_native_value=0.,max_native_value=2000.)]
        zones=[('r1',0,{'supply_air_damper_percentage_command':3,'reheat_valve_percentage_command':4}),
               ('r2',1,{'supply_air_damper_percentage_command':5,'reheat_valve_percentage_command':6})]
        self.ahu_controllers=[dict(run_discrete_idx=0,temp_idx=0,pressure_idx=1,zones=zones)]
        self._lift_bindings=[(self.norm,[2,3],[4,5])]

    def get_action(self,obs):
        self._hold_left[0]-=1
        action=dict(continuous_action=np.array([-.5,0,1,0,-1,0,-1],dtype=np.float32),discrete_action=np.array([1],dtype=np.int32))
        self.last_parent_action={k:v.copy() for k,v in action.items()}
        return action

    def _denormalize_zone_temp(self,value):return value

    def native(self,n,value):return n['min_native_value']+(value+1)/2*(n['max_native_value']-n['min_native_value'])

    def native_pressure(self,h,value):return max(200.,self.native(self._pressure_norms[h],value))


class HeldFeedbackTest(unittest.TestCase):
    def test_mixed_cold_room_prevents_colder_sat(self):
        sat,q=room_feedback([293.9,297.5],294,297,290,[1,1],True,True)
        self.assertGreater(sat,290)
        self.assertLessEqual(sat,290.5)
        self.assertLess(q[0],1)
        self.assertGreater(q[1],1)

    def test_disabled_wrapper_exact_action_and_hold_parity(self):
        cls=make_feedback_class(FakeParent);p=cls();p.configure_feedback('disabled');ref=FakeParent()
        obs=np.array([297.4,295.5,2,.5,2,2])
        for _ in range(3):
            a,b=p.get_action(obs),ref.get_action(obs)
            for k in a:np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(p._hold_left,ref._hold_left)

    def test_active_feedback_changes_commands_within_declared_bounds(self):
        cls=make_feedback_class(FakeParent);p=cls();p.configure_feedback('both')
        action=p.get_action(np.array([297.4,295.5,2,.5,2,2]))
        self.assertEqual(p.feedback_changes,1)
        self.assertTrue(np.all(np.abs(action['continuous_action'])<=1))
        self.assertEqual(p._hold_left,[4])

    def test_capacity_veto_retains_whole_parent_action(self):
        cls=make_feedback_class(FakeParent);p=cls();p.configure_feedback('both')
        action=p.get_action(np.array([297.4,295.5,.02,.9,2,2]))
        np.testing.assert_array_equal(action['continuous_action'],p.last_parent_action['continuous_action'])
        self.assertEqual(p.feedback_vetoes,1)


if __name__=='__main__':unittest.main()

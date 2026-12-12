import copy
import unittest
import numpy as np
from round2_room_dynamics import FEATURES,RoomDynamics,PublicRoomFeatures
from test_round2_held_feedback import FakeParent


class Base(FakeParent):
    occupancy_idx=6;water_discrete_idx=1;water_temp_idx=7
    def __init__(self):
        super().__init__();self.ahu_controllers[0].update(ahu_id='a',recirc_idx=2,oat_idx=8)
        self.field_names=['unused']*9+['hws_supply_water_temperature_sensor']
        self.metadata={'action_normalization_metadata':{'a_recirculation_percentage_command':dict(self.norm,min_native_value=0.,max_native_value=1.)}}


class DynamicsTests(unittest.TestCase):
    def test_no_learning_until_target_arrives_and_inputs_copied(self):
        m=RoomDynamics(1);m.observe([295.]);x=np.zeros((1,len(FEATURES)));x[:,0]=1
        m.queue(x,[295.]);x[:]=0
        self.assertEqual(m.samples,0);self.assertFalse(m.weights.any())
        m.observe([295.2]);self.assertEqual(m.samples,1);self.assertGreater(m.weights[0,0],0)

    def test_cannot_overwrite_pending_target(self):
        m=RoomDynamics(1);m.observe([295]);x=np.zeros((1,len(FEATURES)))
        m.queue(x,[295])
        with self.assertRaises(ValueError):m.queue(x,[295])

    def test_reset_erases_all_knowledge(self):
        m=RoomDynamics(1);m.observe([295]);x=np.ones((1,len(FEATURES)));m.queue(x,[295]);m.observe([296]);m.reset()
        self.assertEqual(m.samples,0);self.assertFalse(m.weights.any());self.assertIsNone(m.pending);self.assertIsNone(m.fast)

    def test_finite_online_fit_on_known_increment_law(self):
        m=RoomDynamics(1,ridge=.01);t=np.array([295.]);m.observe(t)
        for i in range(400):
            x=np.zeros((1,len(FEATURES)));x[0,0]=1;x[0,5]=-(i%7)/6
            m.queue(x,t);t=t+.01+.1*x[:,5];m.observe(t)
        self.assertLess(abs(m.predict(x)[0]-(.01+.1*x[0,5])),.005)

    def setup_features(self):
        base=Base();e=PublicRoomFeatures(base);obs=np.array([273.,275.,2.,.5,2.,2.,1.,1.,280.,330.])
        context=e.context(obs)
        action={'continuous_action':np.array([-.5,0,1,0,-1,0,-1,0.]),'discrete_action':np.array([1,0])}
        return e,context,action

    def test_cold_mixed_air_replaces_sat_setpoint_proxy(self):
        e,c,a=self.setup_features();t=np.array([273.,275.]);x=e.features(t,t*0,t,t,c,a)
        q=2*.5*np.sqrt(.5)
        self.assertAlmostEqual(x[0,5],q*(274-273)/10)
        self.assertAlmostEqual(x[1,5],q*(274-275)/10)
        a['discrete_action'][0]=0
        np.testing.assert_array_equal(e.features(t,t*0,t,t,c,a)[:,5],0)

    def test_forecast_does_not_train_or_mutate_filter_state(self):
        e,c,a=self.setup_features();m=RoomDynamics(2);t=np.array([295.,296.]);m.observe(t)
        before=copy.deepcopy(m.__dict__);f=m.forecast(e,c,t,np.zeros(2),a,a,steps=6)
        self.assertEqual(f.shape,(7,2));self.assertEqual(m.samples,before['samples']);self.assertIsNone(m.pending)
        for name in ('weights','covariance','fast','slow'):np.testing.assert_array_equal(getattr(m,name),before[name])


if __name__=='__main__':unittest.main()

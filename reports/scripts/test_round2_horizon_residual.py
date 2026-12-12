import unittest
import numpy as np
from round2_horizon_residual import HorizonResidual,baseline_path
from round2_schedule_forcing import ScheduleForcing


class Inputs:
    def features(self,t,trend,fast,slow,context,action):
        x=np.zeros((len(t),11));x[:,5]=action.get('q',0)*(context.get('outside',290)-np.asarray(t))/10;return x


class HorizonTests(unittest.TestCase):
    def start(self):
        m=HorizonResidual(1);m.observe([295],0);m.set_frame(0,0);m.observe([295],1);m.set_frame(1,1)
        m.queue(Inputs(),{}, {},np.array([295.]),{},np.zeros((1,4)),np.zeros(1),1);return m

    def test_horizon_labels_arrive_separately(self):
        m=self.start();self.assertFalse(m.counts.any());m.observe([295.3],2)
        self.assertEqual(m.counts[0,0,0],1);self.assertEqual(m.counts[0,0,1],0)
        self.assertGreater(m.weights[0,0,0,0],.27);self.assertEqual(m.weights[0,0,1,0],0)
        m.set_frame(2,1);m.queue(Inputs(),{}, {},np.array([295.3]),{},np.zeros((1,4)),np.zeros(1),2)
        m.observe([295.4],3);self.assertEqual(m.counts[0,0,1],1)

    def test_origin_inputs_copied_not_replaced_by_future_gain(self):
        m=self.start();old=m.pending[0]['gain'].copy();gain=np.ones((1,4))
        m.observe([295],2);m.set_frame(2,1);m.queue(Inputs(),{}, {},np.array([295.]),{},gain,np.zeros(1),2)
        np.testing.assert_array_equal(m.pending[0]['gain'],old)

    def test_mode_switch_discards_incompatible_pending_targets(self):
        m=self.start();m.observe([295],2);m.set_frame(2,0)
        self.assertFalse(m.pending);self.assertEqual(m.tag(),(1,0))
        self.assertFalse(m.weights[1].any())

    def test_signed_horizon_curve_not_repeated_one_step(self):
        m=self.start();m.weights[0,0,:,0]=[.3,.4,.5,.6,.7,.8,-.1]
        np.testing.assert_array_equal(m.correction(7)[:,0],[.3,.4,.5,.6,.7,.8,-.1])
        np.testing.assert_array_equal(m.correction(7,'age_only')[:,0],np.full(7,.3))
        m.reset();self.assertFalse(m.weights.any());self.assertFalse(m.pending)

    def test_reference_response_retained(self):
        m=self.start();model=ScheduleForcing(1);model.base.gain[0,0]=.3
        m.weights[0,0,:,0]=np.arange(7)/10;b=np.zeros((1,8));a={'q':1.};candidate={'q':1.1};e=Inputs()
        ref=m.forecast(model,e,{}, {},[295],b,a,a,a,7);p=m.forecast(model,e,{}, {},[295],b,a,a,candidate,7)
        oldref=model.base.forecast(e,{},[295],b,a,a,7);old=model.base.forecast(e,{},[295],b,a,candidate,7)
        np.testing.assert_allclose(p-ref,old-oldref,atol=1e-12,rtol=0)

    def test_baseline_uses_past_weather_only_first_step(self):
        p=baseline_path(Inputs(),{'outside':300},{'outside':290},[295],{'q':1},{'q':1},np.array([[1.,0,0,0]]),np.zeros(1),2)
        self.assertAlmostEqual(p[0,0],294.5);self.assertAlmostEqual(p[1,0],295.05)


if __name__=='__main__':unittest.main()

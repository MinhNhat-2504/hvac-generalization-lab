import copy
import unittest
import numpy as np
from round2_anchored_forcing import AnchoredForcing


class Inputs:
    def features(self,t,trend,fast,slow,context,action):
        x=np.zeros((len(t),11));x[:,5]=action['air'];return x


class AnchorTests(unittest.TestCase):
    def model(self):
        m=AnchoredForcing(1);m.gain[0,0]=.4;m.previous_delta=np.array([.1]);m.previous_u=np.array([[-.2,0,0,0]])
        return m

    def test_unchanged_inputs_reproduce_latest_increment(self):
        m=self.model();a={'air':-.2};p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),a,a,1)
        self.assertAlmostEqual(p[0,0],295.1)

    def test_changed_input_adds_identified_increment(self):
        m=self.model();a={'air':-.3};p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),a,a,1)
        self.assertAlmostEqual(p[0,0],295+.1+.4*(-.3+.2))

    def test_previous_command_is_used_for_sensor_age(self):
        m=self.model();p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),{'air':-.2},{'air':-.3},7)
        self.assertAlmostEqual(p[0,0],295.1);self.assertAlmostEqual(p[-1,0],295+.1+6*.06)

    def test_pending_frame_does_not_replace_received_increment(self):
        m=self.model();before=m.previous_delta.copy();x=np.zeros((1,11));x[0,5]=-1;m.queue(x,[295])
        np.testing.assert_array_equal(m.previous_delta,before)
        self.assertAlmostEqual(m.background(np.zeros((1,8)),1)[0],.18)

    def test_reset_clears_anchor_and_gain(self):
        m=self.model();m.reset();self.assertIsNone(m.previous_delta);self.assertFalse(m.gain.any())
        p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),{'air':-.2},{'air':-.3},7)
        np.testing.assert_array_equal(p,295*np.ones((7,1)))

    def test_forecast_does_not_train_or_mutate(self):
        m=self.model();before=copy.deepcopy((m.gain,m.previous_delta,m.previous_u));a={'air':-.2}
        m.forecast(Inputs(),{},[295],np.zeros((1,8)),a,a,7)
        for a,b in zip((m.gain,m.previous_delta,m.previous_u),before):np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()

import copy
import unittest
import numpy as np
from round2_direct_forcing import DirectForcing


class DirectTests(unittest.TestCase):
    def test_no_training_until_future_target_received(self):
        m=DirectForcing(1);x=np.zeros((1,11));m.observe([295]);m.queue(x,[295])
        self.assertEqual(m.bg[1]['samples'],0);m.observe([296]);self.assertEqual(m.bg[1]['samples'],1)

    def test_seven_step_target_not_used_early(self):
        m=DirectForcing(1);x=np.zeros((1,11))
        for i in range(7):
            m.observe([295+i*.1]);self.assertEqual(m.bg[7]['samples'],0);m.queue(x,[295+i*.1])
        m.observe([295.7]);self.assertEqual(m.bg[7]['samples'],1)

    def test_input_copies_and_pending_overwrite(self):
        m=DirectForcing(1);x=np.zeros((1,11));m.queue(x,[295]);x[:,5]=1
        self.assertEqual(m.frames[-1]['u'][0,0],0)
        with self.assertRaises(ValueError):m.queue(x,[295])

    def test_reset_erases_gains_history_and_background(self):
        m=DirectForcing(1);m.gain[:]=2;m.queue(np.zeros((1,11)),[295]);m.reset()
        self.assertFalse(m.gain.any());self.assertFalse(m.frames);self.assertFalse(m.pending);self.assertIsNone(m.previous_delta)

    def test_differenced_gain_recovers_excited_known_input(self):
        m=DirectForcing(1);t=295.
        for i in range(1000):
            m.observe([t]);x=np.zeros((1,11));x[0,5]=[0.,-.3,-.1,-.5][i%4]
            m.queue(x,[t]);t+=.02+.4*x[0,5]
        m.observe([t]);self.assertAlmostEqual(m.gain[0,0],.4,delta=.002)

    def test_background_current_gain_residual_adjustment(self):
        m=DirectForcing(1);state=m.bg[7];state['samples']=50;state['cov'][:]=np.eye(8);state['xy'][0,0]=3;state['xu'][0,0,0]=2
        b=np.zeros((1,8));b[0,0]=1
        self.assertEqual(m.background(b,7)[0],3);m.gain[0,0]=1;self.assertEqual(m.background(b,7)[0],1)

    def test_forecasting_does_not_update_learner_or_read_target(self):
        class Extract:
            def features(self,t,*args):
                x=np.zeros((len(t),11));x[:,5]=-.1;return x
        m=DirectForcing(1);m.gain[0,0]=.5;before=copy.deepcopy(m.gain);b=np.zeros((1,8))
        pred=m.forecast(Extract(),{},[295],b,{}, {},7)
        self.assertAlmostEqual(pred[-1,0],294.65);np.testing.assert_array_equal(m.gain,before);self.assertEqual(m.gain_samples,0)


if __name__=='__main__':unittest.main()

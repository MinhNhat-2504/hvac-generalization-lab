import unittest
import numpy as np
from round2_history_background import HistoryBackground,history_features
from round2_schedule_forcing import ScheduleForcing


class Inputs:
    def features(self,t,trend,fast,slow,context,action):
        x=np.zeros((len(t),11));x[:,5]=action.get('q',0)*(290-np.asarray(t))/10;return x


class HistoryTests(unittest.TestCase):
    def frame(self,m,i,mode,t=295):m.observe([t],i);m.set_frame(i,mode)
    def queue(self,m,i,g=None):m.queue(Inputs(),{},{},[295],{},np.zeros((1,4)) if g is None else g,np.zeros(1),np.zeros((1,8)),i)

    def test_stable_label_only_arrives_at_its_horizon(self):
        m=HistoryBackground(1);self.frame(m,0,0);self.queue(m,0);self.assertFalse(m.counts.any())
        self.frame(m,1,0,296);self.assertEqual(m.counts[0],1);self.assertEqual(m.counts[1],0)
        self.queue(m,1);self.frame(m,2,0);self.assertEqual(m.counts[1],1)

    def test_cross_mode_labels_dropped_before_background_update(self):
        m=HistoryBackground(1);self.frame(m,0,0);self.queue(m,0);self.frame(m,1,1,296)
        self.assertFalse(m.counts.any());self.assertFalse(m.event_labels);self.assertFalse(m.pending)

    def test_event_updates_only_mode_after_subtracting_origin_background(self):
        m=HistoryBackground(1);self.frame(m,0,0);self.frame(m,1,1)
        m.weights[:,0,0]=.2;m.counts[:]=48;self.queue(m,1);m.weights[:,0,0]=10
        self.frame(m,2,1,295.5)
        self.assertAlmostEqual(m.event_labels[0]['residual'][0],.3)
        self.assertEqual(m.counts[0],48);self.assertEqual(m.mode_counts[0,0,0],1)

    def test_minimum_samples_and_reset(self):
        m=HistoryBackground(1);x=history_features(np.zeros((1,8)));m.weights[:,0,0]=1;m.counts[:]=47
        self.assertFalse(m.background(x,7).any());m.counts[:]=48;self.assertTrue((m.background(x,7)==1).all())
        m.reset();self.assertFalse(m.weights.any());self.assertFalse(m.mode_weights.any());self.assertFalse(m.pending)

    def test_origin_gain_is_frozen(self):
        m=HistoryBackground(1);self.frame(m,0,0);g=np.zeros((1,4));self.queue(m,0,g);g[:]=100
        self.assertFalse(m.pending[0]['gain'].any())

    def test_action_response_separation(self):
        m=HistoryBackground(1);self.frame(m,0,0);model=ScheduleForcing(1);model.base.gain[0,0]=.2
        m.weights[:,0,0]=.2;m.counts[:]=48;e=Inputs();b=np.zeros((1,8));a={'q':1};c={'q':1.2}
        p=m.forecast(model,e,{},{},[295],b,a,a,c,7);r=m.forecast(model,e,{},{},[295],b,a,a,a,7)
        expected=model.base.forecast(e,{},[295],b,a,c,7)-model.base.forecast(e,{},[295],b,a,a,7)
        np.testing.assert_allclose(p-r,expected,atol=1e-12,rtol=0)


if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from round2_signal_experts import SignalExperts


class SignalExpertTests(unittest.TestCase):
    def test_only_arrived_next_sensor_updates_scores(self):
        m=SignalExperts(1);m.observe([290.],1);m.queue([[290.,291.,289.]],1)
        self.assertEqual(m.samples,0)
        with self.assertRaises(ValueError):m.observe([291.],3)
        self.assertEqual(m.samples,0);m.observe([291.],2);self.assertEqual(m.samples,1)

    def test_warmup_and_predict_are_state_free(self):
        m=SignalExperts(1);m.observe([290.],1);before=m.loss.copy();p,w=m.predict([[290.123456,291.,289.]])
        self.assertEqual(p[0],290.123456);np.testing.assert_array_equal(w,[[1,0,0]]);np.testing.assert_array_equal(m.loss,before)

    def test_learns_a_distinct_signal_without_target_oracle_at_prediction(self):
        m=SignalExperts(1);m.observe([290.],1)
        for i in range(1,101):
            p=np.array([[291.,290.,292.]]);m.predict(p);m.queue(p,i);m.observe([290.],i+1)
        _,w=m.predict([[291.,290.,292.]])
        self.assertGreater(w[0,1],.95);self.assertAlmostEqual(w.sum(),1.)

    def test_reset_clears_scores_scale_and_pending(self):
        m=SignalExperts(1);m.observe([290.],1);m.queue([[291.,290.,292.]],1);m.observe([290.],2);m.reset()
        self.assertEqual(m.samples,0);self.assertIsNone(m.pending);self.assertFalse(m.loss.any());np.testing.assert_array_equal(m.scale,[.01])

    def test_future_predictions_do_not_change_existing_weights(self):
        m=SignalExperts(1);m.observe([290.],1)
        for i in range(1,51):m.queue([[291.,290.,292.]],i);m.observe([290.],i+1)
        _,a=m.predict([[291.,290.,292.]]);_,b=m.predict([[100.,200.,300.]])
        np.testing.assert_array_equal(a,b)

    def test_no_pending_overwrite_or_input_alias(self):
        m=SignalExperts(1);m.observe([290.],1);p=np.array([[291.,290.,292.]]);m.queue(p,1);p[:]=0
        self.assertEqual(m.pending[1][0,0],291.)
        with self.assertRaises(ValueError):m.queue(p,1)


if __name__=='__main__':unittest.main()

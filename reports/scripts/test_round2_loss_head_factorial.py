import unittest
import numpy as np
from run_round2_loss_head_factorial import Readout
from round2_signal_experts import SignalExperts


class FactorialTests(unittest.TestCase):
    def test_clipped_arm_exact_with_inherited_learner(self):
        rng=np.random.default_rng(8);a=Readout(3,True);b=SignalExperts(3)
        for i in range(1,90):
            t=290+rng.normal(size=3);p=290+rng.normal(size=(3,3))
            a.receive(t,i);b.observe(t,i);x,w=a.issue(p,i);y,v=b.predict(p);b.queue(p,i)
            np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(w,v)

    def test_unclipped_scores_consume_only_previous_prediction(self):
        a=Readout(1,False);a.receive([290.],1);a.issue([[291.,310.,290.]],1)
        np.testing.assert_array_equal(a.loss,0);a.receive([290.],2)
        np.testing.assert_allclose(a.loss,[[1.,20.,0.]])
        with self.assertRaises(ValueError):a.receive([290.],4)

    def test_input_copy_and_finite_convex_prediction(self):
        a=Readout(1,False)
        for i in range(1,70):
            a.receive([290.],i);p=np.array([[290.,350.,150.]])
            value,w=a.issue(p,i);p[:]=0
            self.assertTrue(np.isfinite(value).all());self.assertAlmostEqual(w.sum(),1)
            self.assertGreaterEqual(value[0],150);self.assertLessEqual(value[0],350)
            self.assertEqual(a.pending[1][0,0],290)


if __name__=='__main__':unittest.main()

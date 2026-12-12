import unittest
import numpy as np
from round2_reheat_increment import ReheatIncrement,heat_history


class IncrementTests(unittest.TestCase):
    def test_heat_lags_are_past_only_and_zero_after_two_steps(self):
        dose=np.zeros((5,1,1,4));dose[0,0,0,3]=1;raw=np.zeros((5,1,5))
        a=heat_history(dose,raw)
        np.testing.assert_array_equal(a[:,0,::2],[[1,0,0],[0,1,0],[0,0,1],[0,0,0],[0,0,0]])
        dose[3:]=10;np.testing.assert_array_equal(heat_history(dose,raw)[:3],a[:3])

    def test_no_heat_identity_even_if_ready_and_nonzero_weights(self):
        m=ReheatIncrement(2);m.weights[:]=2;m.count[:]=100;m.excited[:]=10
        correction,ready,active=m.predict(np.zeros((2,6)))
        np.testing.assert_array_equal(correction,0);self.assertTrue(ready.all());self.assertFalse(active.any())

    def test_only_next_received_label_updates_and_copies_inputs(self):
        m=ReheatIncrement(1);b=np.ones((1,3));h=np.ones((1,6));s=np.zeros((1,3))
        m.observe([290.],1);m.queue(b,h,[290.],s,[True],1);h[:]=0
        m.observe([291.],2);m.queue(b,h,[290.],s,[True],2);self.assertFalse(m.weights.any())
        m.observe([290.],3);self.assertTrue(m.weights.any());self.assertEqual(m.count[0],1)
        with self.assertRaises(ValueError):m.observe([290.],5)

    def test_mode_or_headcount_change_excludes_pair(self):
        for change in (0,1,2):
            m=ReheatIncrement(1);s=np.zeros((1,3));m.observe([290.],1);m.queue(np.ones((1,3)),np.ones((1,6)),[290.],s,[True],1)
            m.observe([291.],2);s[0,change]=1;m.queue(np.zeros((1,3)),np.zeros((1,6)),[290.],s,[True],2);m.observe([290.],3)
            self.assertFalse(m.weights.any());self.assertEqual(m.count[0],0)

    def test_transition_guard_excludes_labels_and_reset_clears_state(self):
        m=ReheatIncrement(1)
        for i in (1,2):m.observe([290.+i],i);m.queue(np.ones((1,3)),np.ones((1,6))*i,[290.],np.zeros((1,3)),[False],i)
        m.observe([295.],3);self.assertFalse(m.weights.any());m.reset();self.assertIsNone(m.previous);self.assertIsNone(m.index)

    def test_differencing_removes_constant_background_residual(self):
        models=[ReheatIncrement(1),ReheatIncrement(1)]
        for i in range(1,80):
            for j,m in enumerate(models):
                m.observe([290.+.01*i+5*j],i)
                m.queue(np.ones((1,3)),np.ones((1,6))*.1*i,[290.],np.zeros((1,3)),[True],i)
        np.testing.assert_allclose(models[0].weights,models[1].weights,atol=1e-12,rtol=0)


if __name__=='__main__':unittest.main()

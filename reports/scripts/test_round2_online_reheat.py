import unittest
import numpy as np
from round2_online_reheat import OnlineReheat


class OnlineReheatTests(unittest.TestCase):
    def frame(self,m,i):m.queue(np.array([290.]),np.zeros((1,3)),np.full((1,22),i/100),np.array([[1.,1.,2.]]),i)

    def test_only_delivered_next_label_learns(self):
        m=OnlineReheat(1);self.frame(m,0)
        self.assertEqual(m.labels,0)
        with self.assertRaises(ValueError):m.observe([290.],2)
        self.assertEqual(m.labels,0);m.observe([290.],1);self.assertEqual(m.labels,1)

    def test_no_pending_overwrite_or_mutation(self):
        m=OnlineReheat(1);self.frame(m,0)
        with self.assertRaises(ValueError):self.frame(m,1)
        before=m.gain.copy();m.predict(np.zeros((1,3)),np.zeros((1,22)),np.array([.3]))
        np.testing.assert_array_equal(m.gain,before)

    def test_insufficient_excitation_falls_back(self):
        m=OnlineReheat(1)
        for i in range(60):
            m.queue(np.array([290.]),np.zeros((1,3)),np.zeros((1,22)),np.array([[1.,1.,2.]]),i);m.observe([290.],i+1)
        p,_,ready=m.predict(np.zeros((1,3)),np.zeros((1,22)),np.array([.3]))
        self.assertFalse(ready[0]);np.testing.assert_array_equal(p,[[.3],[.3]])

    def test_reset_erases_knowledge(self):
        m=OnlineReheat(1);self.frame(m,0);m.observe([291.],1);m.reset()
        self.assertIsNone(m.last);self.assertEqual(m.labels,0);self.assertFalse(m.gain.any())

    def test_synthetic_effective_scale_learns_without_future_labels(self):
        m=OnlineReheat(1);temp=290.
        for i in range(120):
            h=np.full((1,22),float(i%2));m.queue(np.array([temp]),np.zeros((1,3)),h,np.array([[1.,1.,2.]]),i)
            temp+=.2*h[0,0];m.observe([temp],i+1)
        self.assertGreater(m.gain[0,0,3],.19);self.assertGreater(m.excited[0],8)


if __name__=='__main__':unittest.main()

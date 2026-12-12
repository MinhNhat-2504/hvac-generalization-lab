import unittest
import numpy as np
from round2_bounded_gate import transform,vote,predict_model

class BoundedTests(unittest.TestCase):
    def test_only_two_history_coordinates_are_bounded(self):
        x=np.ones((1,12));x[0,10]=100;x[0,11]=-100
        z=transform(x,np.zeros(18),np.ones(18));self.assertEqual(z[0,9],3.);self.assertEqual(z[0,10],-3.);self.assertEqual(z[0,0],1.)
    def test_more_extreme_history_does_not_change_bounded_input(self):
        x=np.ones((1,12));x[:,10:]=100;a=transform(x,np.zeros(18),np.ones(18));x[:,10:]=1000
        np.testing.assert_array_equal(a,transform(x,np.zeros(18),np.ones(18)))
    def test_neighbors_do_not_multiply_votes_from_same_state(self):
        z=np.array([[0.],[.001],[.01],[.02]]);labels=np.array([1.,1.,0.,0.]);states=np.array(['a','a','b','c'])
        self.assertLess(vote(z,labels,states,np.array([0.])),.5)
    def test_vote_stable_for_far_queries_and_zero_amplitude(self):
        self.assertTrue(np.isfinite(vote(np.array([[0.],[1.],[2.]]),np.array([0.,1.,0.]),np.array(['a','b','c']),np.array([1000.]))))
        model=dict(mean=np.zeros(18),scale=np.ones(18),weights=np.zeros(19),constant=0.,train_z=np.zeros((1,18)),labels=[0.],states=['a'],amplitude=None)
        _,g,a=predict_model(model,np.ones((1,12)));np.testing.assert_array_equal(g,0.);np.testing.assert_array_equal(a,0.)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from round2_reheat_groups import complete_link_groups,fit_groups,test_groups as evaluate_groups


class GroupTests(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(15);x=rng.normal(size=(160,2));h=rng.normal(size=(160,3))
        h[:,1]=3*h[:,0]+2*x[:,0]-.4
        return h,x,np.arange(160),np.arange(160)+1

    def test_future_inputs_cannot_change_past_groups(self):
        h,x,i,l=self.data();a=fit_groups(h,x,i,l,100)
        h[100:]*=100;x[100:]+=100
        self.assertEqual(a,fit_groups(h,x,i,l,100))
        self.assertLess(a['latest_fit_origin'],100);self.assertLessEqual(a['latest_available_label'],100)

    def test_scaled_alias_remains_alias_on_future_inputs(self):
        h,x,i,l=self.data();fit=fit_groups(h,x,i,l,100)
        self.assertEqual(fit['groups'],[[0,1],[2]])
        result=evaluate_groups(fit,h,x,i,l,160)
        self.assertLess(result['pairs'][0]['future_relative_rmse'],1e-12)

    def test_future_divergence_does_not_refit_scale(self):
        h,x,i,l=self.data();fit=fit_groups(h,x,i,l,100);scale=fit['pairs'][0]['positive_scale']
        h[100:,1]+=10*h[100:,0]
        self.assertTrue(evaluate_groups(fit,h,x,i,l,160)['pairs'][0]['exceeds_10percent'])
        self.assertEqual(fit['pairs'][0]['positive_scale'],scale)

    def test_no_transitive_chain_merging(self):
        graph=np.array([[1,1,0],[1,1,1],[0,1,1]],dtype=bool)
        self.assertEqual(complete_link_groups(graph,np.ones(3,dtype=bool)),[[0,1],[2]])

    def test_missing_excitation_and_unavailable_labels(self):
        h,x,i,l=self.data();l[:100]=1000
        self.assertEqual(fit_groups(h,x,i,l,100)['status'],'insufficient_history')
        h[:]=0;l=np.arange(160)+1
        fit=fit_groups(h,x,i,l,100)
        self.assertEqual(fit['groups'],[]);self.assertEqual(fit['unsupported_shapes'],[0,1,2])


if __name__=='__main__':unittest.main()

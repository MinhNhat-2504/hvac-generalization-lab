import copy
import unittest
import numpy as np
from round2_deployment_gate import predict


def bundle():
    members=[]
    for i in range(6):
        p=float(i>=3)
        classifier=dict(mean=[0.]*18,scale=[1.]*18,constant=p,weights=[0.]*19)
        bounded=dict(**classifier,train_z=[[0.]*18],labels=[p],states=['state'],amplitude=None)
        members.append(dict(bounded=bounded,reference=dict(classifier=classifier,amplitude=None)))
    return dict(members=members)


class DeploymentTests(unittest.TestCase):
    def test_no_identity_and_permutation_invariance(self):
        b=bundle();x=np.ones((6,12));before=copy.deepcopy(b)
        score,pred=predict(b,x);reverse,pred2=predict(dict(members=list(reversed(b['members']))),x)
        self.assertEqual(b,before)
        for n in score:np.testing.assert_array_equal(score[n],reverse[n])
        for n in pred:np.testing.assert_array_equal(pred[n],pred2[n])
        np.testing.assert_array_equal(score['primary'],.5)

    def test_batch_equals_single_and_rejects_bad_features(self):
        b=bundle();x=np.ones((2,12));s,p=predict(b,x)
        for i in range(2):
            a,c=predict(b,x[i:i+1])
            for n in s:np.testing.assert_array_equal(s[n][i:i+1],a[n])
            for n in p:np.testing.assert_array_equal(p[n][i:i+1],c[n])
        for bad in (np.ones((1,13)),np.full((1,12),np.nan)):
            with self.assertRaises(ValueError):predict(b,bad)

if __name__=='__main__':unittest.main()

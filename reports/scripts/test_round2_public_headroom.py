import unittest
import numpy as np
from round2_public_headroom import envelope,score,calibrate,metrics

class HeadroomTests(unittest.TestCase):
    def setUp(self):self.x=np.array([295.,.067,.1296,292.28,310.44,20.,1.,1.,.1396,5.,0.,0.])
    def test_kink_envelope_contains_dense_grid_and_asymmetry(self):
        from round2_public_headroom import interval
        for vc in (.03,.14):
            x=self.x.copy();x[8]=vc;o=envelope(x,.4);lo,hi=interval(.4)
            for a in np.linspace(lo,hi,501):
                q,v,S,W,P=x[1:6];L=min(q*(W-S),q*(308.15-S));k=np.sqrt(P)*(W-S)
                z=(min(a*k*vc,L)-min(a*k*v,L))/10
                self.assertLessEqual(o['contrast_interval'][0]-1e-14,z);self.assertGreaterEqual(o['contrast_interval'][1]+1e-14,z)
    def test_public_subset_and_no_input_mutation(self):
        x=self.x.copy();o=envelope(x,.1);x[[0,6,7,9,10,11]]+=100
        self.assertEqual(o,envelope(x,.1));np.testing.assert_array_equal(self.x,self.x.copy())
    def test_abstention_not_counted_as_flat(self):
        r=score(self.x,False);self.assertIsNotNone(r);o=envelope(self.x,r+1e-9)
        self.assertEqual(o['decision'],-1);m=metrics([False],[o]);self.assertEqual(m['flat_decisive_recall'],0.);self.assertEqual(m['abstentions'],1)
    def test_reset_and_unsupported_label(self):
        x=self.x.copy();x[1]=0
        self.assertIsNone(score(x,True));self.assertEqual(calibrate([x],[True],['b'])['unsupported'],1)
        self.assertEqual(calibrate([self.x],[True],['a'])['radius'],0.)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from analyze_round2_readout_envelope import convex_error_bound


class EnvelopeTests(unittest.TestCase):
    def test_targets_inside_and_outside_hull(self):
        b,_,_=convex_error_bound([[1,3],[1,3],[1,3]],[2,0,5])
        np.testing.assert_array_equal(b,[0,1,2])

    def test_every_convex_mixture_respects_bound(self):
        rng=np.random.default_rng(49);p=rng.normal(size=(100,21));w=rng.uniform(size=p.shape);w/=w.sum(axis=1,keepdims=True);y=rng.normal(size=100)
        bound,_,_=convex_error_bound(p,y)
        self.assertTrue(np.all(bound<=abs(np.sum(w*p,axis=1)-y)+1e-12))


if __name__=='__main__':unittest.main()

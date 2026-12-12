import unittest
import numpy as np
from analyze_round2_signal_diagnosis import attribute


class AttributionTests(unittest.TestCase):
    def test_closure_with_error_sign_changes(self):
        rng=np.random.default_rng(42)
        components=rng.normal(size=(15,4,3));weights=rng.dirichlet([1,1,1],size=(15,4))
        pred=(weights*components).sum(axis=-1);baseline=rng.normal(size=pred.shape)
        target=rng.normal(size=pred.shape)
        excess,parts=attribute(pred,baseline,target,components,weights)
        np.testing.assert_allclose(parts.sum(axis=-1),excess,atol=1e-12)

    def test_no_change(self):
        baseline=np.ones((2,3));components=np.ones((2,3,3));weights=np.full_like(components,1/3)
        excess,parts=attribute(baseline,baseline,np.zeros_like(baseline),components,weights)
        np.testing.assert_array_equal(excess,0);np.testing.assert_array_equal(parts,0)


if __name__ == '__main__': unittest.main()

import unittest
import numpy as np
from analyze_round2_history_neighbors import neighbors,lag_bin,summarize


class NeighborTests(unittest.TestCase):
    def match(self,origins,features,modes,counts=None,comfort=None):
        o=np.array(origins);x=np.array(features,dtype=float)[:,None];n=np.ones(len(o)) if counts is None else np.array(counts);c=np.ones(len(o)) if comfort is None else np.array(comfort)
        return neighbors(len(o)-1,o,o+1,x,np.array(modes),n,c)

    def test_unavailable_future_label_cannot_match_even_with_identical_features(self):
        d=self.match([300,301,304,303],[.1,.2,0,0],[1,2,2,1])
        self.assertEqual(d['cross'],1);self.assertEqual(d['same'],0)

    def test_exact_public_count_and_comfort_strata_required(self):
        self.assertIsNone(self.match([300,301,302],[0,0,0],[1,2,1],[1,2,1]))
        self.assertIsNone(self.match([300,301,302],[0,0,0],[1,2,1],comfort=[1,0,1]))

    def test_distance_lag_sensitivity_uses_no_targets(self):
        d=self.match([300,310,312,320],[.021,.02,.1,0],[1,2,1,1])
        self.assertEqual(d['cross'],1);self.assertEqual(d['balanced_same'],0)
        self.assertEqual(list(lag_bin(np.array([6,7,72,73,288,289]))),[0,1,1,2,2,3])

    def test_missing_support_is_reported(self):
        self.assertEqual(summarize([]),dict(pairs=0,regions=0))
        self.assertIsNone(self.match([300,301],[0,0],[1,1]))


if __name__=='__main__':unittest.main()

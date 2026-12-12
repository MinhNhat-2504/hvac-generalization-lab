"""Regression checks for the dose-only control's constant-column encoding."""
import unittest
import numpy as np
from round2_reheat_groups import fit_groups,test_groups as evaluate_groups


class DirectControlTests(unittest.TestCase):
    def test_constant_placeholder_preserves_pure_scaled_alias(self):
        rng=np.random.default_rng(32);signal=rng.normal(size=100)
        h=np.column_stack([signal,4*signal,rng.normal(size=100)]);ix=np.arange(100)
        fit=fit_groups(h,np.zeros((100,1)),ix,ix+1,64)
        self.assertEqual(fit['groups'],[[0,1],[2]])
        future=evaluate_groups(fit,h,np.zeros((100,1)),ix,ix+1,100)
        self.assertLess(future['pairs'][0]['future_relative_rmse'],1e-12)

    def test_direct_alias_breaks_without_future_refit(self):
        rng=np.random.default_rng(33);signal=rng.normal(size=100);h=np.column_stack([signal,2*signal]);ix=np.arange(100)
        fit=fit_groups(h,np.zeros((100,1)),ix,ix+1,64);h[64:,1]+=signal[64:]
        self.assertTrue(evaluate_groups(fit,h,np.zeros((100,1)),ix,ix+1,100)['pairs'][0]['exceeds_10percent'])


if __name__=='__main__':unittest.main()

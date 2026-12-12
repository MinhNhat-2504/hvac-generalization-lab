import unittest
import numpy as np
from analyze_round2_loss_background import score_states,correction_parts


class LossBackgroundTests(unittest.TestCase):
    def test_current_and_future_errors_do_not_enter_current_scores(self):
        errors=np.ones((60,2,3));changed=errors.copy();changed[40:]=100
        a=score_states(errors);b=score_states(changed)
        np.testing.assert_array_equal(a[:41],b[:41]);self.assertFalse(np.array_equal(a[41],b[41]))

    def test_common_scale_preserves_instant_ranking_and_clipping_can_tie(self):
        errors=np.array([[[.01,2.,3.]],[[1.,1.,1.]]]);s=score_states(errors)
        np.testing.assert_allclose(s[1,0,0],[.0001,.02,.03])
        np.testing.assert_allclose(s[1,1,0],[.01,2.,3.])
        np.testing.assert_allclose(s[1,2,0],[.01,.1,.1])

    def test_signed_terms_close_error_change_with_cancellation(self):
        baseline=np.array([[2.,-2.,0.]]);target=np.zeros_like(baseline)
        terms=np.array([[[-3.,2.],[3.,-2.],[1.,-1.]]])
        parts=correction_parts(baseline,target,terms)
        np.testing.assert_allclose(parts.sum(axis=-1),abs(baseline+terms.sum(axis=-1))-abs(baseline))


if __name__=='__main__':unittest.main()

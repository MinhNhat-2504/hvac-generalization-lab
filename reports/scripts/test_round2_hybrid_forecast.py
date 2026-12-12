import unittest
import numpy as np
from round2_hybrid_forecast import one_step,trajectory,damped_path,simple_mask


class HybridTests(unittest.TestCase):
    def test_occupied_steady_uses_linear_and_transitions_use_dynamics(self):
        p=np.array([[290]*4,[291]*4,[292]*4,[293]*4],dtype=float)
        np.testing.assert_array_equal(one_step(p,[0,1,2,3],True),[291,293,291,293])

    def test_empty_uses_original_dynamic_prediction(self):
        p=np.arange(12,dtype=float).reshape(4,3)
        np.testing.assert_array_equal(one_step(p,[0,1,2],False),p[3])

    def test_damped_trend_agrees_at_one_step_and_stays_bounded(self):
        result=damped_path([295],[1],np.array([1,2,7,100]))
        self.assertEqual(result[0,0],296);self.assertEqual(result[1,0],296.5)
        self.assertLessEqual(result[-1,0],297)

    def test_same_action_reference_is_background_exactly(self):
        ref=np.ones((6,2))*294
        p=trajectory([295,296],[.1,-.1],ref,ref,[2,1],True)
        np.testing.assert_allclose(p[:,0],damped_path([295],[.1],np.arange(2,8))[:,0])
        np.testing.assert_array_equal(p[:,1],ref[:,1])

    def test_learned_action_response_is_preserved(self):
        ref=np.ones((6,2))*295;candidate=ref+np.arange(12).reshape(6,2)/100
        for occupied in (True,False):
            a=trajectory([296,297],[.01,.02],ref,candidate,[2,1],occupied)
            b=trajectory([296,297],[.01,.02],ref,ref,[2,1],occupied)
            np.testing.assert_allclose(a-b,candidate-ref,atol=1e-12,rtol=0)

    def test_inputs_are_not_mutated(self):
        p=np.arange(8,dtype=float).reshape(4,2)+290;before=p.copy();one_step(p,[0,2],True)
        np.testing.assert_array_equal(p,before)

    def test_nonfinite_inputs_and_invalid_state_are_rejected(self):
        with self.assertRaises(ValueError):one_step(np.full((4,1),np.nan),[2],True)
        with self.assertRaises(ValueError):simple_mask([4],True)


if __name__=='__main__':unittest.main()

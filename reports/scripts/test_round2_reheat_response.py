import unittest
import numpy as np
from round2_reheat_response import valve_branch,effect_metrics


class ReheatTests(unittest.TestCase):
    def test_only_selected_valve_changes_and_original_is_untouched(self):
        a=dict(continuous_action=np.array([.5,.2,-.4]),discrete_action=np.array([1,1]))
        b,delta=valve_branch(a,1,'down_10pp')
        self.assertAlmostEqual(delta,-.1);np.testing.assert_array_equal(a['continuous_action'],[.5,.2,-.4])
        np.testing.assert_array_equal(b['discrete_action'],a['discrete_action']);self.assertEqual(b['continuous_action'][0],.5)

    def test_saturation_and_closure_report_effective_amplitudes(self):
        a=dict(continuous_action=np.array([1.]),discrete_action=np.array([1]))
        self.assertEqual(valve_branch(a,0,'up_10pp')[1],0.)
        self.assertEqual(valve_branch(a,0,'closed')[1],-1.)

    def test_sham_and_signed_effect(self):
        a=dict(continuous_action=np.array([.2]),discrete_action=np.array([1]))
        np.testing.assert_array_equal(valve_branch(a,0,'sham')[0]['continuous_action'],a['continuous_action'])
        result=effect_metrics(np.array([[294.,295.]]),np.array([[293.,295.1]]),np.array([[295.,295.]]),np.array([[295.,295.]]),0)
        self.assertAlmostEqual(result['target_actual_K'][0],-2.);self.assertAlmostEqual(result['target_error_K'][0],1.)


if __name__=='__main__':unittest.main()

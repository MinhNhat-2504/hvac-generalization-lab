import unittest
import numpy as np
from round2_thermal_residual import ThermalResidual,arrival_projection


class ThermalResidualTests(unittest.TestCase):
    def test_updates_only_arrived_label_and_copies_design(self):
        m=ThermalResidual(1);b=np.ones((1,4));u=np.ones((1,5));r=np.array([0])
        m.observe([290.],1);m.queue(b,u,r,[290.],[True],1);b[:]=0
        self.assertFalse(m.weights.any());m.observe([291.],2);self.assertTrue(m.weights.any())
        self.assertEqual(m.count[0,0],1)
        with self.assertRaises(ValueError):m.observe([290.],4)

    def test_no_training_during_guarded_transition(self):
        m=ThermalResidual(1);m.observe([290.],1);m.queue(np.ones((1,4)),np.ones((1,5)),[0],[290.],[False],1);m.observe([300.],2)
        self.assertFalse(m.weights.any());self.assertFalse(m.count.any())

    def test_partitioned_background_does_not_change_unexcited_block(self):
        m=ThermalResidual(1,response=False);m.observe([290.],1)
        m.queue(np.ones((1,4)),np.zeros((1,5)),[2],[290.],[True],1);m.observe([291.],2)
        self.assertTrue(m.weights[0,8:12].any());self.assertFalse(m.weights[0,:8].any());self.assertFalse(m.weights[0,12:].any())

    def test_low_support_falls_back_and_reset_clears_state(self):
        m=ThermalResidual(1);m.observe([290.],1)
        value,ready=m.predict(np.ones((1,4)),np.ones((1,5)),[0],[290.],[291.])
        self.assertEqual(value[0],291);self.assertFalse(ready[0]);m.queue(np.ones((1,4)),np.ones((1,5)),[0],[290.],[True],1)
        m.reset();self.assertIsNone(m.pending);self.assertIsNone(m.index);self.assertFalse(m.weights.any())

    def test_arrival_envelope_only_changes_guarded_origins(self):
        result=arrival_projection(np.array([[3.,0.],[3.,0.]]),np.ones((2,2)),np.full((2,2),2.),[True,False])
        np.testing.assert_array_equal(result,[[2.,1.],[3.,0.]])

    def test_zero_thermal_features_match_no_response_arm(self):
        a=ThermalResidual(1,response=True);b=ThermalResidual(1,response=False)
        for i in range(1,61):
            for m in (a,b):
                m.observe([290.+i*.001],i);m.queue(np.ones((1,4)),np.zeros((1,5)),[0],[290.],[True],i)
        for m in (a,b):m.observe([290.061],61)
        va,_=a.predict(np.ones((1,4)),np.zeros((1,5)),[0],[290.],[290.]);vb,_=b.predict(np.ones((1,4)),np.zeros((1,5)),[0],[290.],[290.])
        np.testing.assert_array_equal(va,vb)


if __name__=='__main__':unittest.main()

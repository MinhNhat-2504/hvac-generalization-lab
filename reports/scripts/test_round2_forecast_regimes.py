import unittest
import numpy as np
from round2_forecast_regimes import RegimeLabels


class RegimeTests(unittest.TestCase):
    def test_zero_flow_has_no_cooling_label(self):
        x=np.zeros((2,11));x[:,9]=1;x[:,5]=-1
        _,mode,_,gap=RegimeLabels().update(x)
        np.testing.assert_array_equal(mode,[4,4]);np.testing.assert_array_equal(gap,[0,0])

    def test_mode_partition_and_simultaneous_reheat(self):
        x=np.zeros((5,11));x[1:,9]=1;x[:,7]=1;x[[1,3],5]=-.1;x[[2,3],6]=.01
        _,mode,_,_=RegimeLabels().update(x)
        np.testing.assert_array_equal(mode,[0,1,2,3,4])

    def test_fan_transition_window_and_reset(self):
        r=RegimeLabels();x=np.zeros((1,11))
        for _ in range(7):state,_,age,_=r.update(x)
        self.assertEqual(state[0],0);x[:,9]=1
        for i in range(6):
            state,_,age,_=r.update(x);self.assertEqual(state[0],1);self.assertEqual(age[0],i+1)
        self.assertEqual(r.update(x)[0][0],2);x[:,9]=0
        self.assertEqual(r.update(x)[0][0],3)

    def test_future_frame_does_not_change_prior_labels(self):
        r=RegimeLabels();x=np.zeros((1,11));first=r.update(x);x[:,9]=1;r.update(x)
        self.assertEqual(first[0][0],3);self.assertEqual(first[2][0],1)


if __name__=='__main__':unittest.main()

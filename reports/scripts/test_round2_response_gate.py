import unittest
import numpy as np
from round2_response_gate import features,fit_classifier,probability,fit_model,predict_model

class GateTests(unittest.TestCase):
    def test_horizon_does_not_change_response_class_features(self):
        x=np.ones((2,12));x[1,9]=30;np.testing.assert_array_equal(features(x)[0],features(x)[1])
    def test_constant_training_class_has_explicit_fallback(self):
        x=np.ones((4,12));m=fit_classifier(x,np.zeros(4));np.testing.assert_array_equal(probability(m,x),0.)
    def test_no_active_amplitude_and_no_action_preserve_zero_increment(self):
        x=np.ones((12,12));x[:,9]=np.tile([5,10,15,20,25,30],2);m=fit_model(x,np.zeros(12),np.repeat(['a','b'],6))
        _,p,a=predict_model(m,x);np.testing.assert_array_equal(p,0);np.testing.assert_array_equal(a,0)
    def test_classifier_uses_training_statistics_only(self):
        x=np.ones((20,12));x[:,2]=np.r_[np.zeros(10),np.ones(10)];m=fit_classifier(x,np.r_[np.ones(10),np.zeros(10)])
        before=probability(m,x[:1]);changed=x.copy();changed[1:]=999
        np.testing.assert_array_equal(before,probability(m,changed[:1]));self.assertGreater(before[0],.5)

if __name__=='__main__':unittest.main()

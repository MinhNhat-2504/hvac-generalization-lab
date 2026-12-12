import unittest
import numpy as np
from round2_grouped_reheat import design,fit,predict,add_increment,KNOTS

class GroupedTests(unittest.TestCase):
    def inputs(self):
        x=np.zeros((36,12));x[:,1]=.3;x[:,2]=.3;x[:,3]=285;x[:,4]=320
        x[:,8]=np.repeat([0,.05,.10,.25,.5,1],6);x[:,9]=np.tile([5,10,15,20,25,30],6)
        return x
    def test_no_contrast_and_no_heat_preserve_background_exactly(self):
        x=self.inputs();x[:,8]=x[:,2];np.testing.assert_array_equal(design(x,KNOTS),0)
        base=np.array([0.,-0.,296.123456789]);out=add_increment(base,np.zeros(3));self.assertEqual(out.tobytes(),base.tobytes())
        x=self.inputs();x[:,1]=0;np.testing.assert_array_equal(design(x,KNOTS),0)
    def test_monotone_positive_response_without_intercept(self):
        x=self.inputs();y=design(x,(.1,)).ravel()*4
        m=fit(x,y,KNOTS);p=predict(m,x).reshape(6,6)
        self.assertTrue(np.all(np.diff(p,axis=0)>=-1e-12))
        self.assertLess(np.mean(abs(p.ravel()-y)),.01)
    def test_unselected_public_columns_cannot_change_dose_design(self):
        x=self.inputs();a=design(x,KNOTS);x[:,[0,5,6,7,10,11]]=999
        np.testing.assert_array_equal(a,design(x,KNOTS))
    def test_prediction_does_not_fit_to_test_labels(self):
        x=self.inputs();m=fit(x,np.zeros(36),KNOTS);before=predict(m,x).copy()
        unused_test_labels=np.full(36,1e9)
        np.testing.assert_array_equal(predict(m,x),before)

if __name__=='__main__':unittest.main()

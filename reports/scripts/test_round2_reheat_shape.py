import unittest
import numpy as np
from round2_reheat_shape import isotonic,physical_features,drive,fit,predict

class ShapeTests(unittest.TestCase):
    def test_pava_and_nonnegative_projection(self):
        np.testing.assert_allclose(isotonic([3.,1.,2.,-2.]),[1.,1.,1.,1.])
        np.testing.assert_array_equal(isotonic([-3.,-1.,2.]),[0.,0.,2.])
    def test_metric_excludes_history_headcount_and_room_temperature(self):
        x=np.ones((1,12));before=physical_features(x);x[:,[0,6,7,10,11]]=999
        np.testing.assert_array_equal(before,physical_features(x))
    def test_zero_valve_delta_has_zero_drive(self):
        x=np.ones((1,12));x[:,4]=320;x[:,3]=285
        self.assertEqual(drive(x)[0],0.)
    def test_shape_predictions_are_monotone_and_no_identity_input(self):
        rows=[]
        for delta in (-.1,.1):
            a=np.tile([294.,1.,.3,285.,320.,200.,0.,0.,.3+delta,0.,0.,0.],(6,1));a[:,9]=[5,10,15,20,25,30];rows.append(a)
        x=np.concatenate(rows);y=drive(x)*(1-np.exp(-x[:,9]/15));ids=np.repeat(['a','b'],6);states=np.repeat(['s','t'],6)
        m=fit(x,y,ids,states,np.repeat(['A','B'],6));_,p,amp=predict(m,x)
        for name in ('global_monotone','conditional_template'):
            self.assertTrue(np.all(np.diff(abs(amp[name][:6]))>=-1e-12))
            self.assertTrue(np.all(np.diff(abs(amp[name][6:]))>=-1e-12))
        for i in range(12):
            _,single,_=predict(m,x[i:i+1])
            for n in p:np.testing.assert_allclose(p[n][i],single[n][0],atol=1e-12)
    def test_no_active_training_returns_zero_amplitudes(self):
        x=np.tile([294.,1.,.3,285.,320.,200.,0.,0.,.2,0.,0.,0.],(6,1));x[:,9]=[5,10,15,20,25,30]
        m=fit(x,np.zeros(6),np.repeat('a',6),np.repeat('s',6),np.repeat('A',6));_,p,_=predict(m,x)
        for value in p.values():np.testing.assert_array_equal(value,0.)

if __name__=='__main__':unittest.main()

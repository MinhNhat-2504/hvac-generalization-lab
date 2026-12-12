import unittest
import numpy as np
from round2_size_response import features,basis,fit,predict

class SizeTests(unittest.TestCase):
    def data(self):
        x=np.tile([294.,.5,.3,285.,320.,200.,0.,0.,.4,0.,0.,0.],(12,1));x[:,9]=np.tile([5,10,15,20,25,30],2)
        return x,np.repeat([50.,200.],6),np.repeat(['a','b'],6),np.repeat(['s','t'],6),np.repeat(['A','B'],6)
    def test_public_area_and_density_coordinates(self):
        x,a,*_=self.data();f=features(x,a)
        np.testing.assert_allclose(f[:,-2],np.log(a/100.));np.testing.assert_allclose(f[:,-1],np.log1p(100*x[:,1]/a))
        z=basis(x,a,True);np.testing.assert_allclose(z[:,5:],z[:,:5]*100/a[:,None])
        x[:,[0,6,7,10,11]]=999;np.testing.assert_array_equal(features(x,a),f)
    def test_invalid_metadata_rejected(self):
        x,a,*_=self.data()
        for bad in (np.zeros(12),np.full(12,np.nan),np.ones(11)):
            with self.assertRaises(ValueError):features(x,bad)
    def test_no_active_training_and_batch_single(self):
        x,a,ids,s,b=self.data();m=fit(x,np.zeros(12),a,ids,s,b);_,_,p=predict(m,x,a)
        for v in p.values():np.testing.assert_array_equal(v,0.)
        for i in range(12):
            _,_,single=predict(m,x[i:i+1],a[i:i+1])
            for k in p:np.testing.assert_allclose(single[k],[p[k][i]])
    def test_size_signal_and_zero_drive(self):
        x,a,ids,s,b=self.data();y=basis(x,a,True)[:,9]*20
        m=fit(x,y,a,ids,s,b);_,amps,_=predict(m,x,a)
        self.assertLess(np.mean(abs(amps['size']-y)),np.mean(abs(amps['ordinary']-y)))
        x[:,8]=x[:,2];_,amps,p=predict(m,x,a)
        for v in amps.values():np.testing.assert_array_equal(v,0.)
        for v in p.values():np.testing.assert_array_equal(v,0.)

if __name__=='__main__':unittest.main()

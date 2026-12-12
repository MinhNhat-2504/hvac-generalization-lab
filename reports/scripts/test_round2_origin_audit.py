import unittest
import numpy as np
from round2_origin_audit import trace,reanchor,residual_drift


class Extractor:
    def features(self,t,trend,fast,slow,context,action):
        x=np.zeros((len(t),11));x[:,5]=context['supply']-t;x[:,6]=action
        return x


class OriginAuditTests(unittest.TestCase):
    def test_first_context_and_frozen_future_context(self):
        d=trace(Extractor(),dict(supply=300),dict(supply=290),np.array([295.]),[0]*7,np.array([[.1,0,0,0]]),np.zeros(1))
        self.assertAlmostEqual(d['path'][0,0],294.5)
        self.assertAlmostEqual(d['path'][1,0],295.05)

    def test_reanchored_gain_change_preserves_previous_delta(self):
        u=np.array([[3.,2.,1.,0.]]);g=np.array([[.1,.2,.3,.4]]);delta=np.array([.5])
        np.testing.assert_allclose(reanchor(delta,g,u)+(g*u).sum(axis=1),delta)

    def test_residual_drift_closes_with_cancellation(self):
        def event(t,g,f,target):
            return dict(temperature=[t],forcing=[f],target=[target],
                trace=trace(Extractor(),dict(supply=300),dict(supply=290),np.array([t]),[0]*7,np.array([[g,0,0,0]]),np.array([f])))
        a=event(295,.1,0,296);b=event(296,.2,.01,297)
        d=residual_drift(a,b)
        np.testing.assert_allclose(sum(d['parts'].values()),d['residual'])
        b['forcing']=[1.]
        with self.assertRaises(ValueError):residual_drift(a,b)


if __name__=='__main__':unittest.main()

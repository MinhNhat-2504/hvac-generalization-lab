import unittest
import numpy as np
from analyze_round2_horizon_events import delayed_errors,endpoint_split,memory_split


class EventDiagnosticTests(unittest.TestCase):
    def test_future_arriving_label_cannot_enter_origin_estimate(self):
        def label(origin,h,y):return dict(origin=origin,label_index=origin+h,direction=0,age=0,horizon=h,residual=[y])
        rows=delayed_errors([label(10,7,100),label(12,7,200),label(20,7,300)],(2,7,7,1))
        self.assertEqual(rows[1]['prior_count'],0)
        self.assertEqual(rows[1]['estimate'][0],0)
        self.assertEqual(rows[2]['prior_origins'],[10,12])

    def test_signed_endpoint_closure_with_cancelling_components(self):
        d=endpoint_split(np.array([300.]),np.array([2.]),np.array([301.]),np.array([3.]),np.array([301.5]))
        self.assertAlmostEqual(d['total'][0],.5)
        self.assertAlmostEqual(d['label_error'][0],-1)
        self.assertAlmostEqual(d['command_gap'][0],1.5)
        self.assertGreater(abs(d['label_error'][0])+abs(d['command_gap'][0]),abs(d['total'][0]))

    def test_bad_label_clock_rejected(self):
        with self.assertRaises(ValueError):delayed_errors([dict(origin=10,label_index=11,direction=0,age=0,horizon=7,residual=[0])],(2,7,7,1))

    def test_two_event_memory_reconstructs_signed_error(self):
        samples=np.array([[-2.,1.],[.1,2.]]);w=np.zeros(2);cov=10.
        for y in samples:
            k=cov/(.999+cov);w+=k*(y-w);cov=(cov-k*cov)/.999
        result=memory_split(samples,np.array([.4,3.]),w)
        self.assertGreater(result['weights'][0],.47)
        self.assertAlmostEqual(sum(result['weights'])+result['zero_prior_weight'],1.)
        with self.assertRaises(ValueError):memory_split(samples,np.ones(2),np.zeros(2))


if __name__=='__main__':unittest.main()

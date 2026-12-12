import unittest
import numpy as np
from round2_reheat_increment import ReheatIncrement
from run_round2_anchored_reheat import corrections,inputs,forecast_case,CASES


class AnchoredTests(unittest.TestCase):
    def model(self):
        m=ReheatIncrement(1);m.count[:]=100;m.excited[:]=10;m.weights[:,3:]=1
        m.previous=(np.zeros((1,9)),np.array([.2]),np.zeros((1,3)),np.ones(1,dtype=bool));return m

    def test_readout_is_arrived_offset_plus_change_not_absolute_dose(self):
        m=self.model();m.previous[0][:,3:]=2
        c,a,_=corrections(m,np.full((1,6),2.),np.zeros((1,3)))
        self.assertAlmostEqual(c[0],.2);self.assertAlmostEqual(a[0],.2)

    def test_no_anchor_leaks_across_stratum_or_zero_heat(self):
        m=self.model();c,a,_=corrections(m,np.ones((1,6)),np.ones((1,3)));np.testing.assert_array_equal(c,0);np.testing.assert_array_equal(a,0)
        c,a,_=corrections(m,np.zeros((1,6)),np.zeros((1,3)));np.testing.assert_array_equal(c,0);np.testing.assert_array_equal(a,0)

    def test_future_input_suffix_cannot_change_four_case_prefix(self):
        for case in CASES:
            trace,h,s,t,base=inputs('__'.join(case));a=forecast_case(trace,h,s,t,base)
            trace['dose'][600:]*=1.1;trace['raw'][600:,:,1]=0;t[600:]+=1;base[600:]+=1;h['features'][600:]*=1.1;h['predictions'][600:]+=1
            s['mode'][600:]=1-s['mode'][600:];s['age_mode'][600:]=1-s['age_mode'][600:]
            b=forecast_case(trace,h,s,t,base);np.testing.assert_array_equal(a['prediction'][:600],b['prediction'][:600])

    def test_frozen_background_identity_outside_heat_and_arrival(self):
        for case in CASES:
            trace,h,s,t,base=inputs('__'.join(case));a=forecast_case(trace,h,s,t,base);mask=(~a['arrival_guard'])[:,None]&~a['heat_active']
            np.testing.assert_array_equal(a['prediction'][:,4][mask],base[mask])


if __name__=='__main__':unittest.main()

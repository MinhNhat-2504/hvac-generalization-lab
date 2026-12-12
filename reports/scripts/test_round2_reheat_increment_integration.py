import unittest
import numpy as np
from run_round2_reheat_increment import inputs,forecast_case,CASES


class IntegrationTests(unittest.TestCase):
    def test_future_inputs_do_not_change_any_four_case_prefix(self):
        for case in CASES:
            trace,h,s,t,base=inputs('__'.join(case));a=forecast_case(trace,h,s,t,base)
            trace['dose'][600:]*=1.1;trace['raw'][600:,:,1]=0;t[600:]+=1;base[600:]+=1;h['features'][600:]*=1.1;h['predictions'][600:]+=1
            s['mode'][600:]=1-s['mode'][600:];s['age_mode'][600:]=1-s['age_mode'][600:]
            b=forecast_case(trace,h,s,t,base)
            np.testing.assert_array_equal(a['prediction'][:600],b['prediction'][:600]);np.testing.assert_array_equal(a['correction'][:600],b['correction'][:600])

    def test_all_case_stable_zero_heat_background_identity(self):
        for case in CASES:
            trace,h,s,t,base=inputs('__'.join(case));a=forecast_case(trace,h,s,t,base)
            mask=(~a['arrival_guard'])[:,None]&~a['heat_active']
            np.testing.assert_array_equal(a['prediction'][:,3][mask],base[mask])
            np.testing.assert_array_equal(a['prediction'][:,2][~a['heat_active']],base[~a['heat_active']])


if __name__=='__main__':unittest.main()

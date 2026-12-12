import unittest
import numpy as np
from round2_arrival_accounting import annotations,account

class AccountingTests(unittest.TestCase):
    def data(self):
        a=dict(case=np.repeat(['a','b'],6),origin=np.zeros(12,int),arm=np.repeat('plus',12),building=np.repeat(['A','B'],6),y=np.r_[0.,.1,.2,.3,.4,.5,np.zeros(6)])
        for g in ('physical','size'):a['score_'+g]=np.r_[np.full(6,.8),np.full(6,.2)]
        for amp in ('ordinary','size'):a['amplitude_'+amp]=np.full(12,.2 if amp=='ordinary' else .3)
        for name,g,amp in (('matched','physical','ordinary'),('gate_only','size','ordinary'),('amplitude_only','physical','size'),('primary','size','size')):a['prediction_'+name]=np.where(a['score_'+g]>=.5,a['amplitude_'+amp],0.)
        return a
    def test_horizon_slice_retains_full_curve_active_label(self):
        a=self.data();_,_,cells=annotations(a);m=np.zeros(12,bool);m[[0,6]]=True;r=account(a,m,cells)
        self.assertEqual(cells['primary'][0],'tp');self.assertEqual(r['variants']['primary']['cells']['fp']['error_K'],0.)
        self.assertAlmostEqual(r['variants']['primary']['cells']['tp']['error_K'],.15)
    def test_common_denominator_cells_and_factor_effects(self):
        a=self.data();_,_,cells=annotations(a);r=account(a,np.ones(12,bool),cells)
        self.assertAlmostEqual(r['symmetric_2x2_gate_effect_K'],0.)
        self.assertAlmostEqual(r['primary_minus_matched_K'],r['symmetric_2x2_amplitude_effect_K'])
        for v in r['variants'].values():self.assertAlmostEqual(v['mae_K'],sum(c['error_K'] for c in v['cells'].values()))
    def test_false_negative_excess_zero(self):
        a=self.data();a['score_size'][:6]=.1
        for n in ('gate_only','primary'):a['prediction_'+n][:6]=0
        _,_,cells=annotations(a);r=account(a,np.ones(12,bool),cells)
        self.assertAlmostEqual(r['variants']['primary']['cells']['fn']['excess_K'],0.)

if __name__=='__main__':unittest.main()

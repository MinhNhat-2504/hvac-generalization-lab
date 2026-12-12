import unittest
import numpy as np
from diagnose_round2_grouped_reheat import action_masks,score

class DiagnosticTests(unittest.TestCase):
    def fixture(self,values):
        n=len(values);x=np.zeros((n,12));x[:,2]=.5;x[:,8]=np.asarray(values)+.5
        return dict(x=x,case=np.full(n,'case'),origin=np.zeros(n,int),building=np.full(n,'b'),y=np.zeros(n),prediction_zero=np.zeros(n),prediction_linear=np.zeros(n),prediction_saturating=np.zeros(n))
    def test_bins_partition_and_exclude_unchanged(self):
        a=self.fixture([0,.05,-.10,.25,.251]);d,m=action_masks(a)
        self.assertEqual(sum(int(m[n].sum()) for n in ('unchanged','step_0_to_005','step_005_to_010','step_010_to_025','step_above_025')),5)
        np.testing.assert_array_equal(m['local_nonzero'],[0,1,1,0,0])
    def test_nearest_keeps_ties_and_horizons_but_not_zero(self):
        a=self.fixture([0,-.05,.05,-.05,.2]);_,m=action_masks(a)
        np.testing.assert_array_equal(m['nearest_nonzero'],[0,1,1,1,0])
    def test_empty_support_is_not_zero_error(self):
        a=self.fixture([.2,.3]);_,m=action_masks(a);s=score(a,m['local_nonzero'])
        self.assertIsNone(s['mae']);self.assertEqual(s['checkpoints'],0)
    def test_buildings_have_equal_weight_with_unequal_rows(self):
        a=self.fixture([.1]*4);a['building']=np.array(['a','b','b','b']);a['prediction_linear']=np.array([4.,0,0,0]);s=score(a,np.ones(4,bool))
        self.assertEqual(s['mae']['linear'],2.)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from round2_schedule_diagnostic import response_drift


class DiagnosticTests(unittest.TestCase):
    def trace(self,response):
        x=np.zeros((1,1,4));x[0,0,0]=response
        return dict(contributions=x,same_reference_u=x,path=[[295+response]])

    def test_unchanged_candidate_has_no_effect_drift(self):
        old=self.trace(.1);new=self.trace(.2)
        d=response_drift(old,old,new,new,np.ones((1,4)))
        self.assertEqual(d['endpoint'][0],0);self.assertFalse(d['channels'].any())

    def test_same_gain_pressure_contrast_changes_with_temperature(self):
        # q*(SAT-T): changing q by1 has -5Kproxy at T295 but -6 at T296.
        d=response_drift(self.trace(0),self.trace(-5),self.trace(0),self.trace(-6),np.ones((1,4)))
        self.assertAlmostEqual(d['endpoint'][0],-1);self.assertAlmostEqual(d['shifted_reference'][0,0],-1)

    def test_recursive_remainder_closes(self):
        old=self.trace(0);new=self.trace(-2);new['same_reference_u']=np.zeros((1,1,4))
        d=response_drift(old,old,old,new,np.ones((1,4)))
        self.assertAlmostEqual(d['recursive_feedback'][0,0],-2)

    def test_bad_decomposition_rejected(self):
        old=self.trace(0);new=self.trace(-1);new['path']=[[300]]
        with self.assertRaises(ValueError):response_drift(old,old,old,new,np.ones((1,4)))


if __name__=='__main__':unittest.main()

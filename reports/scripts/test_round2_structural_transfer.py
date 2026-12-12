import copy
import unittest
import numpy as np
from unittest.mock import patch
from round2_structural_response import predict

class StructuralTests(unittest.TestCase):
    def data(self):
        x=np.tile([295.,.0632455532,.08483884,292.6916809,327.4237671,20.,1.,1.,.08483884,5.,0.,0.],(3,1));x[:,8]=[.08483884,.18483884,.03483884]
        return {'members':[{'bounded':{}} for _ in range(6)]},x
    @patch('round2_structural_response.probabilities',side_effect=lambda m,x:(np.zeros(len(x)),np.full(len(x),.7)))
    def test_reference_identity_and_directional_plateau(self,_):
        m,x=self.data();p,c,_=predict(m,x);np.testing.assert_array_equal(p['primary'],[False,False,True]);self.assertEqual(c[0],0.);self.assertEqual(c[1],0.);self.assertLess(c[2],0.)
    @patch('round2_structural_response.probabilities',side_effect=lambda m,x:(np.zeros(len(x)),np.full(len(x),.7)))
    def test_batch_single_and_inputs_immutable(self,_):
        m,x=self.data();old=copy.deepcopy(m);xx=x.copy();p,c,s=predict(m,x)
        for i in range(3):
            pp,cc,ss=predict(m,x[i:i+1]);self.assertEqual(cc[0],c[i]);self.assertEqual(ss[0],s[i])
            for n in p:self.assertEqual(pp[n][0],p[n][i])
        np.testing.assert_array_equal(x,xx);self.assertEqual(m,old)
    @patch('round2_structural_response.probabilities',side_effect=lambda m,x:(np.zeros(len(x)),np.full(len(x),.7)))
    def test_zero_flow_and_invalid_input(self,_):
        m,x=self.data();x[:,1]=0.;p,c,_=predict(m,x);np.testing.assert_array_equal(c,0.);np.testing.assert_array_equal(p['primary'],False)
        x[:,5]=-1
        with self.assertRaises(ValueError):predict(m,x)
    @patch('round2_structural_response.probabilities',side_effect=lambda m,x:(np.zeros(len(x)),np.full(len(x),.7)))
    def test_receipts_preserve11commands_and_ignore_future(self,_):
        from run_round2_structural_transfer import receipt_arms
        m,x=self.data();state=dict(index=12,target=0,public_origin=dict(received_temperature_K=[295.],raw_flow_valve_supply_water_pressure=[x[0,1:6].tolist()],headcount=1.,comfort_mode=1))
        prefix=[dict(received_temperature_K=[294.+i*.01]) for i in range(20)];action=dict(continuous_action=np.array([2*x[0,2]-1]),discrete_action=np.array([1,1]))
        arms=receipt_arms(state,prefix,action,0,m);changed=copy.deepcopy(prefix);changed[12:]=[None]*8
        self.assertEqual(arms,receipt_arms(state,changed,action,0,m));self.assertEqual(len(arms),11)
        byname={a['name']:a for a in arms};self.assertEqual(byname['reference']['action'],byname['zero']['action'])
        self.assertFalse(byname['plus_100']['predicted_active']['primary']);self.assertTrue(byname['minus_100']['predicted_active']['primary'])

if __name__=='__main__':unittest.main()

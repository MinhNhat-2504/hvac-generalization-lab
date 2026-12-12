import copy
import unittest
import numpy as np
from round2_local_valves import BRANCHES,REQUESTS,local_action,aliases,public_features

class LocalValveTests(unittest.TestCase):
    def test_signed_steps_clip_and_only_change_one_valve(self):
        for v in (0.,.005,.18845,.995,1.):
            ref=dict(continuous_action=np.array([.3,2*v-1,.7],np.float32),discrete_action=np.array([1,0]))
            before=(float(ref['continuous_action'][1])+1)/2
            for name in BRANCHES:
                a,f,d=local_action(ref,1,name)
                self.assertAlmostEqual(f,np.clip(before+REQUESTS[name],0,1),places=7)
                np.testing.assert_array_equal(a['continuous_action'][[0,2]],ref['continuous_action'][[0,2]])
                np.testing.assert_array_equal(a['discrete_action'],ref['discrete_action'])
                self.assertFalse(np.shares_memory(a['continuous_action'],ref['continuous_action']))
                self.assertAlmostEqual(d,f-before)
    def test_boundary_duplicates_and_zero_are_audit_aliases(self):
        ref=dict(continuous_action=np.array([1.],np.float32),discrete_action=np.array([1]))
        rows=[dict(name=n,action=local_action(ref,0,n)[0]) for n in BRANCHES]
        alias=aliases(rows)
        for n in ('sham','zero','plus_010','plus_025','plus_050','plus_100'):self.assertEqual(alias[n],'reference')
        self.assertIsNone(alias['minus_010'])
    def test_features_do_not_depend_on_future_labels_or_private_state(self):
        prefix=[dict(received_temperature_K=[290+i]) for i in range(10)]
        s=dict(index=6,target=0,public_origin=dict(received_temperature_K=[296],raw_flow_valve_supply_water_pressure=[[.3,.2,285,320,20]],headcount=0,comfort_mode=0))
        b=dict(valve_fraction=.21);a=public_features(s,prefix,b)
        s['private_telemetry']={'heat':1e9};b['public_received_temperature_K']=[[1e9]]*7
        for row in prefix[7:]:row['received_temperature_K']=[1e9]
        np.testing.assert_array_equal(a,public_features(s,prefix,b));self.assertEqual(a.shape,(6,12))
    def test_exact_control_commands_and_invalid_arm(self):
        ref=dict(continuous_action=np.array([-.12345],np.float32),discrete_action=np.array([1]))
        for n in ('reference','sham','zero'):
            a,_,d=local_action(ref,0,n);self.assertEqual(a['continuous_action'].tobytes(),ref['continuous_action'].tobytes());self.assertEqual(d,0.)
        with self.assertRaises(ValueError):local_action(ref,0,'invalid')

if __name__=='__main__':unittest.main()

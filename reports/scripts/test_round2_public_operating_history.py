import copy
import unittest
import numpy as np
from round2_public_operating_history import project,summarize,events

class HistoryTests(unittest.TestCase):
    def data(self):
        prefix=[]
        for i in range(45):prefix.append(dict(index=i,raw=[[.2,.25,290.,330.,20.]],received_temperature_K=[294.+i*.01],headcount=0.,comfort_mode=0,pump_on=1,command=dict(continuous_action=[-.5],discrete_action=[1,1]),next_received_temperature_K=[999.]))
        return dict(vavs=['VAV_1'],public_metadata=dict(ahu_zone_assignments={'ahu_1':['room_1']}),public_prefix=prefix),dict(index=40,target=0,vav='VAV_1',valve_index=0)
    def test_future_suffix_and_next_received_invariance(self):
        t,s=self.data();before=project(t,s);changed=copy.deepcopy(t)
        for row in changed['public_prefix']:row['next_received_temperature_K']=[-999.]
        changed['public_prefix'][41:] = [None]*4;changed['branches']='forbidden';np.testing.assert_array_equal(before,project(changed,s))
    def test_summary_and_event_causal_boundary(self):
        t,s=self.data()
        for i in (10,20,39,40):t['public_prefix'][i]['raw'][0][1]=.5;t['public_prefix'][i]['command']['continuous_action']=[0.]
        a=project(t,s);v=summarize(a,12);self.assertEqual(len(v),14);self.assertTrue(np.isfinite(v).all())
        es=events(a);self.assertTrue(es);self.assertTrue(all(e['last_received_index']<=40 for e in es));self.assertFalse(any(e['index']>=39 for e in es))
    def test_mapping_and_history_fail_loudly(self):
        t,s=self.data();s['vav']='VAV_2'
        with self.assertRaises(ValueError):project(t,s)
        t,s=self.data();t['public_prefix'][20]['index']=999
        with self.assertRaises(ValueError):project(t,s)

if __name__=='__main__':unittest.main()

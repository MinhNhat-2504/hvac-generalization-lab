import copy
import unittest
import numpy as np
from round2_reheat_ladder import BRANCHES
from pack_round2_reheat_cohort import table_for_state,FEATURES


def fixture():
    prefix=[dict(received_temperature_K=[290.+i]) for i in range(10)]
    branches=[]
    for j,name in enumerate(BRANCHES):
        branches.append(dict(name=name,valve_fraction=j/10,public_received_temperature_K=[[290.+i+j] for i in range(7)],private_physical_temperature_K=[[291.+i+j] for i in range(7)]))
    state=dict(index=6,target=0,vav='VAV_1',public_origin=dict(raw_flow_valve_supply_water_pressure=[[.2,.3,280.,320.,1.]],received_temperature_K=[296.],headcount=0.,comfort_mode=0),branches=branches)
    return state,prefix


class PackingTests(unittest.TestCase):
    def test_private_targets_and_future_rows_never_enter_features(self):
        state,prefix=fixture();a=table_for_state(state,prefix);changed=copy.deepcopy(state)
        for branch in changed['branches']:branch['private_physical_temperature_K']=[[999.]]*7
        for i in range(7,10):prefix[i]['received_temperature_K']=[999.]
        b=table_for_state(changed,prefix);np.testing.assert_array_equal(a['public_features'],b['public_features'])
        np.testing.assert_array_equal(a['public_delayed_effect_label_K'],b['public_delayed_effect_label_K'])

    def test_row_roles_horizon_and_delayed_label_index(self):
        state,prefix=fixture();state['branches'][2]['public_received_temperature_K'][1]=[300.]
        a=table_for_state(state,prefix)
        self.assertEqual(a['public_features'].shape,(48,len(FEATURES)));self.assertEqual(a['intervention_row'].sum(),36)
        self.assertEqual(a['public_delayed_effect_label_K'][12],9.)
        np.testing.assert_array_equal(a['public_features'][:6,9],[5,10,15,20,25,30])
        np.testing.assert_array_equal(a['public_features'][:6,10],1.)
        np.testing.assert_array_equal(a['public_features'][:6,11],6.)


if __name__=='__main__':unittest.main()

import copy
import unittest
from round2_sat_flow_paths import mix_action,factorial_effects


class PathTests(unittest.TestCase):
    def setUp(self):
        self.control={'continuous_action':[0.,.1,.2,.3],'discrete_action':[1,0]}
        self.treatment={'continuous_action':[.8,.7,.6,.5],'discrete_action':[0,1]}

    def test_noop_and_inputs_unchanged(self):
        original=copy.deepcopy(self.control)
        result=mix_action(self.control,self.treatment,[0],[1,2])
        self.assertEqual(result,self.control);result['continuous_action'][0]=9
        self.assertEqual(self.control,original)

    def test_sat_only_preserves_run_reheat_and_flow(self):
        result=mix_action(self.control,self.treatment,[0],[1,2],sat=True)
        self.assertEqual(result,{'continuous_action':[.8,.1,.2,.3],'discrete_action':[1,0]})

    def test_flow_path_preserves_sat_and_other_controls(self):
        result=mix_action(self.control,self.treatment,[0],[1,2],flow=True)
        self.assertEqual(result,{'continuous_action':[0.,.7,.6,.3],'discrete_action':[1,0]})

    def test_joint_path_is_not_full_treatment(self):
        result=mix_action(self.control,self.treatment,[0],[1,2],sat=True,flow=True)
        self.assertEqual(result,{'continuous_action':[.8,.7,.6,.3],'discrete_action':[1,0]})
        self.assertNotEqual(result,self.treatment)

    def test_invalid_partition_rejected(self):
        with self.assertRaises(ValueError):mix_action(self.control,self.treatment,[0],[0])
        with self.assertRaises(ValueError):mix_action(self.control,self.treatment,[9],[1])

    def test_interaction_and_remaining_controls_separated(self):
        values={'control':10.,'sat_path':7.,'flow_path':9.,'sat_flow_paths':8.,'treatment_anchor':12.}
        result=factorial_effects({k:{'comfort':v} for k,v in values.items()})
        self.assertEqual(result,dict(sat_path_delta=-3.,flow_path_delta=-1.,interaction=2.,remaining_controls_delta=4.,total_delta=2.))


if __name__=='__main__':unittest.main()

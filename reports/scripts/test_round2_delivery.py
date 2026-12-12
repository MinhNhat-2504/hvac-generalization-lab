import ast,json,unittest
from unittest.mock import patch
import numpy as np
import energy_campaign_worker as b
import round2_state_machine as original
import round2_tuning_scaffold as tune
import manage_round2_shards as shards
from round2_delivery import OUT,full_worker
from test_round2_state_machine import Parent
from types import SimpleNamespace
class Tests(unittest.TestCase):
    def test_shard_partition_private_and_syntax(self):
        plan=b.read(OUT/'shard_plan.json');pairs=[]
        for s in plan['shards']:
            folder=b.REPO/s['folder'];meta=b.read(folder/'kernel-metadata.json');self.assertTrue(meta['is_private']);self.assertFalse(meta['enable_gpu'])
            self.assertEqual(b.sha(folder/'evaluation.ipynb'),s['notebook_sha256'])
            nb=b.read(folder/'evaluation.ipynb');ast.parse(''.join(nb['cells'][0]['source']));pairs.extend((c['building'],c['weather']) for c in s['cases'])
        self.assertEqual(len(pairs),30);self.assertEqual(len(set(pairs)),30)
    def test_upload_needs_matching_explicit_approval(self):
        with patch.object(shards.b,'read',side_effect=[b.read(OUT/'shard_plan.json'),dict(approved_by_user=False)]),patch.object(shards,'cli') as remote:
            with self.assertRaises(AssertionError):shards.upload(0,'not-approved.json')
            remote.assert_not_called()
    def test_full_worker_syntax_and_streaming(self):
        s=full_worker();ast.parse(s);self.assertIn('range(steps)',s);self.assertIn('average_occupancy>0',s);self.assertIn('writer.writerow',s)
    def test_tuning_closed_before_screen(self):
        with patch('pathlib.Path.exists',return_value=False):
            with self.assertRaises(AssertionError):tune.gate()
    def test_parameter_bounds(self):
        for x in ([float('nan'),0,0,0],[-.1,0,0,0],[0,0,0,2]):
            with self.assertRaises(AssertionError):tune.decode(x)
    def test_default_parameterized_policy_matches_current(self):
        ns={};exec(tune.parameterized_source(dict(off_margin_K=5.,weekend_margin_K=8.,initial_recovery_steps=24,recovery_margin_K=0.)),ns)
        spec={k:SimpleNamespace(shape=(4 if k=='continuous_action' else 2,),dtype=np.float32 if k=='continuous_action' else np.int64) for k in ('continuous_action','discrete_action')}
        a=original.make_policy(Parent)({},spec);z=ns['make_policy'](Parent)({},spec)
        sequence=[np.array(x) for x in ([0,0,1,288.],[0,0,1,295.],[0,0,8,290.],[1,1,10,295.],[0,0,1,295.])]
        for obs in sequence*10:
            aa=a.get_action(obs.copy());zz=z.get_action(obs.copy())
            for k in aa:np.testing.assert_array_equal(aa[k],zz[k])
            self.assertEqual(a.mode,z.mode)
    def test_template_is_unqualified_and_self_contained(self):
        folder=OUT/'submission_template';q=b.read(folder/'qualification.json');self.assertFalse(q['qualified']);self.assertFalse((folder/'submission.ipynb').exists())
        src=(folder/'standalone_policy.py').read_text();tree=ast.parse(src)
        modules=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertFalse(any(m and ('hvaclab' in m or 'round2_' in m) for m in modules))
        self.assertEqual(b.sha(folder/'standalone_policy.py'),q['standalone_sha256'])
if __name__=='__main__':unittest.main()

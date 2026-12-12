"""Exercise real public-only receipt preparation before launching simulator."""
import json,unittest,tempfile
from pathlib import Path
import numpy as np
import run_round2_headroom as r

class ReceiptTests(unittest.TestCase):
    def test_all_arms_public_predictions_and_serialization(self):
        source=r.read(r.PARENT/'building_2026120456__denver_7.json');s=source['states'][1]
        state={k:s[k] for k in ('index','target','public_origin')};state['target']=np.int64(state['target'])
        original=r.OUT
        try:
            r.OUT=r.DEV
            arms=r.receipt_arms(state,source['public_prefix'],{k:np.array(v) for k,v in s['branches'][0]['action'].items()},s['valve_index'],r.read(r.PARENT/'comparator.json'))
            self.assertEqual(len(arms),11)
            self.assertTrue(all(a['headroom_model_sha256']==r.sha(r.DEV/'model.json') for a in arms))
            path=r.DEV/'test_serialized.receipt.json';r.write(path,dict(target=state['target'],arms=arms));got=json.loads(path.read_text());self.assertIs(type(got['target']),int)
            for a in arms:
                self.assertIn(a['public_headroom']['decision'],(-1,0,1))
                if a['name'].startswith('plus_'):self.assertEqual(a['public_headroom']['decision'],-1)
        finally:r.OUT=original

if __name__=='__main__':unittest.main()

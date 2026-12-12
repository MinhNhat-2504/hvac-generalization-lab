import json
import unittest
import numpy as np
from run_round2_structural_transfer_serialized import normalized_receipt

class SerializationTests(unittest.TestCase):
    def test_index_only_conversion_and_original_immutable(self):
        payload={'target':np.int64(6),'index':1296,'arms':[{'predicted_active':{'primary':False},'public_x':[[.1,.2]],'proxy_contrast':0.}]}
        converted=normalized_receipt('case@1296.receipt.json',payload)
        self.assertIs(type(converted['target']),int);self.assertIs(type(payload['target']),np.int64)
        self.assertIs(converted['arms'],payload['arms']);self.assertEqual(json.loads(json.dumps(converted))['arms'],payload['arms'])
    def test_other_files_unchanged_and_fractional_index_rejected(self):
        value={'target':np.int64(4)};self.assertIs(normalized_receipt('error.json',value),value)
        with self.assertRaises(ValueError):normalized_receipt('case.receipt.json',{'target':1.5})

if __name__=='__main__':unittest.main()

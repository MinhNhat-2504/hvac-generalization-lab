import unittest
import numpy as np
from analyze_round2_history_regimes import partition


class PartitionTests(unittest.TestCase):
    def test_signed_error_partition_preserves_cancellation_and_mask(self):
        values=np.array([2.,-1.,5.]);labels=np.array([0,1,0]);mask=np.array([True,True,False])
        rows=partition(values,labels,('a','b','empty'),mask)
        self.assertEqual(sum(r['sum'] for r in rows),1.)
        self.assertEqual(rows[0]['count'],1);self.assertIsNone(rows[2]['mean'])

    def test_uncovered_or_misaligned_regions_rejected(self):
        with self.assertRaises(ValueError):partition([1,2],[0,3],('a','b'),[True,True])
        with self.assertRaises(ValueError):partition([1,2],[0],('a',),[True,True])


if __name__=='__main__':unittest.main()

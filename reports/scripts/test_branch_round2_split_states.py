import hashlib
import json
import unittest
from pathlib import Path
from branch_round2_split_states import make_plan,PI_MEMORY,HOLD_MEMORY,REPO


class SplitStateProtocolTest(unittest.TestCase):
    def test_memory_factors_do_not_overlap(self):
        self.assertFalse(set(PI_MEMORY)&set(HOLD_MEMORY))
        self.assertEqual(set(HOLD_MEMORY),{'_hold_left','_held_action'})
        self.assertIn('_water_integral',PI_MEMORY)

    def test_four_factor_order_and_same_control_dates(self):
        plan=make_plan()
        self.assertEqual(list(plan['factors']),['G','S','P','H'])
        self.assertEqual([c['day'] for c in plan['cases']],['2023-06-14','2023-06-12','2023-08-30','2023-08-28'])

    def test_previous_frozen_intervention_source_unchanged(self):
        old=REPO/'reports/scripts/branch_round2_states.py'
        plan=json.loads((REPO/'experiments/round2/analysis/state_branches/protocol.json').read_text())
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(),plan['source_sha256'])


if __name__=='__main__':unittest.main()

import unittest
import energy_campaign_worker as b
import prepare_round2_recovery_expansion as e
class Tests(unittest.TestCase):
 def test_extra_cases_disjoint(self):
  d=b.read(e.OUT/'cohort_draft.json');a={(x['building'],x['weather']) for x in d['development']};z={(x['building'],x['weather']) for x in d['additional_exposed_training']};self.assertEqual(len(a),10);self.assertEqual(len(z),20);self.assertFalse(a&z)
 def test_both_sentinels_in_development(self):
  d=b.read(e.OUT/'cohort_draft.json');a={(x['building'],x['weather']) for x in d['development']};self.assertTrue(all((x['building'],x['weather']) in a for x in d['sentinels']))
 def test_freeze_rejects_incomplete_evidence(self):
  if e.prerequisites()['public_signals_complete']:self.skipTest('Evidence finished since test creation')
  with self.assertRaisesRegex(AssertionError,'incomplete'):e.freeze('not_a_source.py','not_a_decision.json')
  self.assertFalse((e.OUT/'frozen_protocol.json').exists())
if __name__=='__main__':unittest.main()

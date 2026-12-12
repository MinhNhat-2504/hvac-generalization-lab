import copy
import itertools
import json
import unittest
from review_round2_branches import factorial,audit_case,OUT


class BranchReviewTest(unittest.TestCase):
    def test_additive_factors_have_no_interaction(self):
        arms={}
        for t,m,b in itertools.product((0,1),repeat=3):
            arms['control' if (t,m,b)==(0,0,0) else f'{t}{m}{b}']={'comfort':1+2*t-3*m+4*b}
        d=factorial(arms,'comfort')
        self.assertEqual(d,dict(T=2,M=-3,B=4,TM=0,TB=0,MB=0,TMB=0))

    def test_two_factor_interaction_is_finite_difference(self):
        arms={}
        for t,m,b in itertools.product((0,1),repeat=3):
            arms['control' if (t,m,b)==(0,0,0) else f'{t}{m}{b}']={'comfort':5*t*m}
        self.assertEqual(factorial(arms,'comfort')['TM'],5)
        self.assertEqual(factorial(arms,'comfort')['TMB'],0)

    def test_modified_sham_rejected(self):
        p=OUT/'phoenix_4__2023-06-14.json'
        d=json.loads(p.read_text());d['arms']['sham']['rows'][0][1]+=.001
        with self.assertRaisesRegex(ValueError,'Sham'):
            audit_case(d,d['case'],d['protocol_sha256'])


if __name__=='__main__':unittest.main()

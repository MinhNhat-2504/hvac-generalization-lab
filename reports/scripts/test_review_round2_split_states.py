import itertools
import json
import unittest
from review_round2_split_states import contrasts,key,audit,OUT


class SplitReviewTest(unittest.TestCase):
    def test_additive_four_factor_contrasts(self):
        arms={key(b):{'comfort':1+sum(c*v for c,v in zip((2,3,-4,5),b))}
              for b in itertools.product((0,1),repeat=4)}
        c=contrasts(arms)
        self.assertEqual([c[k] for k in 'GSPH'],[2,3,-4,5])
        self.assertTrue(all(v==0 for k,v in c.items() if len(k)>1))

    def test_grid_mass_interaction_not_called_single_effect(self):
        arms={key(b):{'comfort':7*b[0]*b[1]} for b in itertools.product((0,1),repeat=4)}
        c=contrasts(arms)
        self.assertEqual(c['GS'],7)
        self.assertEqual(c['GSPH'],0)

    def test_unselected_boiler_change_rejected(self):
        name='phoenix_4__2023-06-14.json'
        d=json.loads((OUT/name).read_text())
        old=json.loads((OUT.parent/'state_branches'/name).read_text())
        d['arms']['0001']['initial_boiler_K']['_current_temperature']+=1
        with self.assertRaisesRegex(ValueError,'Boiler'):
            audit(d,d['case'],d['protocol_sha256'],d['arms']['control']['rows'],old)


if __name__=='__main__':unittest.main()

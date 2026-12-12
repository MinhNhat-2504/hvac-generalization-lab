"""Selection must retain passing controls and reject underspecified strata."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,REPO/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
selection=load('selection','reports/scripts/select_memory_cases.py')
worker=load('expanded_memory','reports/scripts/isolate_memory_expanded.py')

class StrengtheningTest(unittest.TestCase):
    def records(self):
        rows={}
        for w in ('atlanta_4','singapore_2'):
            for b in ('b0','b1','b2','b3'):
                for arm in ('phase_ctrl','reserve20'):
                    days={}
                    for i in range(3):
                        comfort=.1 if arm=='phase_ctrl' or i==0 else .2
                        days[f'day{i}']=dict(steps=24,first_occupied_epoch=(i+2)*300,
                                             prod_regret=-comfort*24/.6)
                    rows[b,w,arm]=dict(morning_comfort=days)
        return rows

    def test_eight_mornings_four_unique_buildings_and_both_outcomes(self):
        a=selection.select_cases(self.records(),dict(atlanta_4=0,singapore_2=0))
        self.assertEqual(len(a),8)
        self.assertEqual(len({x['building'] for x in a.values()}),4)
        self.assertEqual(sum(x['outcome']=='failed' for x in a.values()),4)
        for x in a.values():self.assertEqual(x['date'],'day1' if x['outcome']=='failed' else 'day0')

    def test_incomplete_or_absent_failed_stratum_cannot_be_filled_silently(self):
        rows=self.records()
        for (b,w,a),record in rows.items():
            if w=='singapore_2' and a=='reserve20':
                for m in record['morning_comfort'].values():m['prod_regret']=-.1*24/.6
        with self.assertRaises(ValueError):selection.select_cases(rows,dict(atlanta_4=0,singapore_2=0))

    def test_epoch_mismatch_rejected(self):
        rows=self.records();rows['b0','atlanta_4','reserve20']['morning_comfort']['day0']['first_occupied_epoch']+=300
        with self.assertRaises(ValueError):selection.select_cases(rows,dict(atlanta_4=0,singapore_2=0))

    def test_state_edit_does_not_reset_projection_or_signed_pi(self):
        p=SimpleNamespace(_zone_integral={'z':1},_zone_u={'z':.2},_hold_left=[4],
                          _held_action=['cached'],_previous_lift_temperatures={'z':295})
        worker.intervene(p,True,True)
        self.assertEqual(p._zone_integral,{})
        self.assertEqual(p._hold_left,[0]);self.assertEqual(p._held_action,[None])
        self.assertEqual(p._zone_u,{'z':.2});self.assertEqual(p._previous_lift_temperatures,{'z':295})

    def test_post_step_reward_epoch_excludes_one_step_from_warmup(self):
        self.assertEqual(selection.warmup_before_reward(0,300),0)
        self.assertEqual(selection.warmup_before_reward(0,576*300),575)
        for target in (0,-300,301):
            with self.assertRaises(ValueError):selection.warmup_before_reward(0,target)

if __name__=='__main__':unittest.main()

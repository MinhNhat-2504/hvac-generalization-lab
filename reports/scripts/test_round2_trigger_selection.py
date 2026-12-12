import unittest
from screen_round2_public_triggers import rank_rules
class Tests(unittest.TestCase):
 def item(self,t,cooling=False,signal='late',gain=-2):return dict(rule=dict(n=3,horizon='first_2h',signal=signal,threshold=t,require_cooling=cooling),loss_change_percent=gain,passed=True)
 def test_isolated_rejected(self):self.assertEqual(rank_rules([self.item(.25)]),[])
 def test_adjacent_pair_kept(self):self.assertEqual(len(rank_rules([self.item(.1),self.item(.25)])),2)
 def test_neighbor_count_before_loss(self):
  r=rank_rules([self.item(.1,gain=-9),self.item(.25,gain=-2),self.item(.5,gain=-3)]);self.assertEqual(r[0]['rule']['threshold'],.25)
 def test_simpler_filter_wins_tie(self):
  r=rank_rules([self.item(.1,True),self.item(.25,True),self.item(.1),self.item(.25)]);self.assertFalse(r[0]['rule']['require_cooling'])
if __name__=='__main__':unittest.main()

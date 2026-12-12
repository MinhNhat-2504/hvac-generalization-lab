import unittest
from analyze_round2_thermal import snapshot,difference,action_bindings,ROOT


class ThermalTimelineTest(unittest.TestCase):
    def test_snapshot_never_looks_into_future(self):
        rows=[{'epoch':100},{'epoch':400}]
        self.assertIsNone(snapshot(rows,99))
        self.assertEqual(snapshot(rows,399)['epoch'],100)
        self.assertIsNone(snapshot(rows,4001))

    def test_room_mean_excludes_interior_wall(self):
        a={'mass':{'room_1':290,'room_2':300,'interior_wall':100}}
        b={'mass':{'room_1':292,'room_2':299,'interior_wall':500}}
        d=difference(a,b,'mass')
        self.assertEqual(d['mean'],.5)
        self.assertEqual(d['max'],2)
        self.assertEqual(len(d['rooms']),2)

    def test_pinned_action_layout_is_read_from_config(self):
        path=ROOT/'smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin'
        b=action_bindings(path)
        self.assertEqual(b['temp'],[0,3,6])
        self.assertEqual(b['pressure'],[1,4,7])
        self.assertEqual(b['sat_bounds'],(285,305))


if __name__=='__main__':unittest.main()

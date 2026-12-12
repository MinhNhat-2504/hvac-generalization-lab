import unittest
from branch_round2_states import make_plan,MEMORY,BOILER


class BranchProtocolTest(unittest.TestCase):
    def test_fixed_failed_and_nearest_preceding_nonfailed_dates(self):
        p=make_plan()
        self.assertEqual([(x['weather'],x['day']) for x in p['cases']],
                         [('phoenix_4','2023-06-14'),('phoenix_4','2023-06-12'),
                          ('denver_6','2023-08-30'),('denver_6','2023-08-28')])

    def test_branch_window_preserves_first_two_occupied_hours(self):
        for case in make_plan()['cases']:
            self.assertGreaterEqual(case['warmup'],0)
            self.assertEqual(case['steps'],48)

    def test_boiler_factor_does_not_transplant_setting_or_billing_cache(self):
        self.assertEqual(BOILER,('_current_temperature','_return_water_temperature_sensor'))
        self.assertNotIn('_burner_heat_rate',BOILER)
        self.assertIn('_hold_left',MEMORY)


if __name__=='__main__':unittest.main()

from datetime import datetime, timezone
import unittest

from review_round2_training import mornings, compare


class MorningAuditTest(unittest.TestCase):
    def test_naive_calendar_not_shifted_by_metadata_timezone(self):
        epoch=datetime(2023,6,14,6,0,tzinfo=timezone.utc).timestamp()
        rows=[dict(epoch=epoch,occupancy=1,comfort=.01)]
        self.assertEqual(set(mornings(rows,True,'US/Pacific')),{'2023-06-14'})
        self.assertEqual(set(mornings(rows,False,'US/Pacific')),{'2023-06-13'})

    def test_two_hours_excludes_endpoint_includes_empty_steps(self):
        rows=[dict(epoch=i*300,occupancy=int(i in (0,24)),comfort=float(i)) for i in range(25)]
        d=next(iter(mornings(rows,True,'US/Pacific').values()))
        self.assertEqual(d['steps'],24)
        self.assertEqual(d['occupied_steps'],1)
        self.assertEqual(d['mean'],11.5)

    def test_regression_tolerance_and_exposure_check(self):
        a={'day':dict(first_epoch=0,steps=24,occupied_steps=24,mean=.01)}
        b={'day':dict(first_epoch=0,steps=24,occupied_steps=24,mean=.010005)}
        self.assertFalse(compare(a,b)[0]['failed'])
        b['day']['mean']=.01002
        self.assertTrue(compare(a,b)[0]['failed'])
        b['day']['steps']=23
        with self.assertRaisesRegex(ValueError,'exposure'):
            compare(a,b)


if __name__=='__main__':
    unittest.main()

import unittest
from run_round2_channel_timing import occupancy_groups


class ChannelTests(unittest.TestCase):
    def event(self,zone='a',value=2.,start='0',end='1',caller='num_occupants'):
        return dict(zone=zone,value=value,start=start,end=end,caller=caller)

    def test_repeated_calls_not_double_counted(self):
        a=self.event();out=occupancy_groups([a,a,self.event(zone='b',value=3.)])
        self.assertEqual(out[0]['total'],5.);self.assertEqual(out[0]['zones'],2)

    def test_intervals_and_callers_separated(self):
        out=occupancy_groups([self.event(),self.event(start='1',end='2'),self.event(caller='execute_step_sim')])
        self.assertEqual(len(out),3)

    def test_inconsistent_repeat_rejected(self):
        with self.assertRaises(ValueError):occupancy_groups([self.event(),self.event(value=3.)])

    def test_empty_and_zero_preserved(self):
        self.assertEqual(occupancy_groups([]),[])
        self.assertEqual(occupancy_groups([self.event(value=0.)])[0]['total'],0.)


if __name__=='__main__':unittest.main()

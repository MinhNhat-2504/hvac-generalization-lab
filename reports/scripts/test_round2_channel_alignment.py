import unittest
import numpy as np
from round2_channel_alignment import ChannelHistory,ArrivalTrend


class AlignmentTests(unittest.TestCase):
    def context(self,outside=300,water=330,people=0):
        return dict(water=water,occupants=people,handlers=[dict(outside=outside,capacity=5)])

    def test_previous_weather_current_completed_occupancy(self):
        h=ChannelHistory();h.receive(self.context());a=h.receive(self.context(301,331,3))
        self.assertEqual((a['water'],a['handlers'][0]['outside'],a['occupants']),(330,300,3))

    def test_history_is_copied_and_reset(self):
        h=ChannelHistory();c=self.context();h.receive(c);c['water']=999
        self.assertEqual(h.receive(self.context())['water'],330)
        h.reset();self.assertEqual(h.receive(self.context(water=335))['water'],335)

    def test_no_future_frame_required(self):
        m=ArrivalTrend();m.receive(0);m.receive(3)
        p=m.forecast();np.testing.assert_array_equal(p[2],np.arange(6,24,3))
        m.receive(100);self.assertEqual(p[2,0],6)

    def test_fixed_window_and_nonnegative(self):
        m=ArrivalTrend()
        for v in (100,0,1,2,3):m.receive(v)
        np.testing.assert_array_equal(m.forecast()[2],np.arange(4,10))
        for v in (2,1,0):m.receive(v)
        self.assertTrue((m.forecast()>=0).all())

    def test_reset_and_bad_observation(self):
        m=ArrivalTrend();m.receive(3);m.reset()
        with self.assertRaises(ValueError):m.forecast()
        with self.assertRaises(ValueError):m.receive(float('nan'))


if __name__=='__main__':unittest.main()

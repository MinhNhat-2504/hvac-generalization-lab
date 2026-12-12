import unittest
import numpy as np
from round2_schedule_forcing import ScheduleForcing


class Inputs:
    def features(self,t,*args):return np.zeros((len(t),11))


class ScheduleTests(unittest.TestCase):
    def test_learns_only_when_next_temperature_arrives(self):
        m=ScheduleForcing(1);x=np.zeros((1,11));m.queue(x,[295],0);m.observe([295])
        m.queue(x,[295],1);self.assertEqual(m.events,0);self.assertEqual(m.coefficient[0],0)
        m.observe([295.3]);self.assertEqual(m.events,1);self.assertGreater(m.coefficient[0],.27)

    def test_pending_mode_does_not_replace_realised_mode(self):
        m=ScheduleForcing(1);x=np.zeros((1,11));m.queue(x,[295],0);m.observe([295])
        m.coefficient[:]=.3;m.queue(x,[295],1)
        self.assertEqual(m.realised_mode,0)
        p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),{}, {},1,1,1)
        self.assertAlmostEqual(p[0,0],295.3)

    def test_age_mode_not_current_flag_is_first_step(self):
        m=ScheduleForcing(1);m.coefficient[:]=.3;m.realised_mode=0
        p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),{}, {},7,0,1)
        self.assertAlmostEqual(p[0,0],295);self.assertAlmostEqual(p[-1,0],296.8)

    def test_off_transition_and_reset(self):
        m=ScheduleForcing(1);m.coefficient[:]=.3;m.realised_mode=1
        p=m.forecast(Inputs(),{},[295],np.zeros((1,8)),{}, {},1,0,0)
        self.assertAlmostEqual(p[0,0],294.7)
        m.reset();self.assertIsNone(m.realised_mode);self.assertFalse(m.coefficient.any());self.assertEqual(m.events,0)

    def test_disabled_exact_old_readout(self):
        m=ScheduleForcing(1);m.coefficient[:]=.3;m.base.previous_delta=np.array([.1]);m.base.previous_u=np.zeros((1,4))
        b=np.zeros((1,8));a=m.forecast(Inputs(),{},[295],b,{}, {},7,0,1,False)
        np.testing.assert_array_equal(a,m.base.forecast(Inputs(),{},[295],b,{}, {},7))


if __name__=='__main__':unittest.main()

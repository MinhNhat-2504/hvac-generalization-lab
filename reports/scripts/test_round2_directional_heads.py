import unittest
import numpy as np
from round2_directional_heads import DirectionalHeads
from round2_schedule_forcing import ScheduleForcing


class Inputs:
    def features(self,t,trend,fast,slow,context,action):
        x=np.zeros((len(t),11));x[:,5]=action.get('q',0)*(290-np.asarray(t))/10;return x


class DirectionalTests(unittest.TestCase):
    def test_off_label_cannot_pull_down_on_estimator(self):
        m=DirectionalHeads(1);x=np.zeros((1,11))
        for t,mode in ((295.,0),(295.,1),(295.3,1),(295.3,0)):
            m.observe([t]);m.queue(x,[t],mode)
        before=m.directional_coefficient['on'].copy();m.observe([295.4])
        np.testing.assert_array_equal(before,m.directional_coefficient['on'])
        self.assertEqual(m.directional_events,dict(on=1,off=1));self.assertEqual(m.directional_coefficient['off'][0],0.)

    def test_delayed_learning_and_reset(self):
        m=DirectionalHeads(1);x=np.zeros((1,11));m.queue(x,[295],0);m.observe([295]);m.queue(x,[295],1)
        self.assertEqual(m.directional_events['on'],0)
        m.observe([295.3]);self.assertGreater(m.directional_coefficient['on'][0],.27)
        m.reset();self.assertFalse(m.directional_coefficient['on'].any());self.assertIsNone(m.realised_mode)

    def test_inherited_shared_learning_unchanged(self):
        m=DirectionalHeads(1);old=ScheduleForcing(1);x=np.zeros((1,11))
        for t,mode in ((295.,0),(295.1,1),(295.4,1),(295.6,0),(295.5,0)):
            for model in (m,old):model.observe([t]);model.queue(x,[t],mode)
            np.testing.assert_array_equal(m.coefficient,old.coefficient);np.testing.assert_array_equal(m.base.gain,old.base.gain)

    def test_separated_pressure_response_retains_old_head(self):
        m=DirectionalHeads(1);m.base.gain[0,0]=.3;m.base.previous_delta=np.zeros(1);m.base.previous_u=np.zeros((1,4))
        m.realised_mode=0;m.directional_coefficient['on'][:]=.3;b=np.zeros((1,8));a={'q':1.};candidate={'q':1.1};e=Inputs()
        reference=m.separated_forecast(e,{},[295],b,a,a,a,7,1,1)
        predicted=m.separated_forecast(e,{},[295],b,a,a,candidate,7,1,1)
        oldref=m.base.forecast(e,{},[295],b,a,a,7);old=m.base.forecast(e,{},[295],b,a,candidate,7)
        np.testing.assert_allclose(predicted-reference,old-oldref,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(reference,m.directional_forecast(e,{},[295],b,a,a,7,1,1))

    def test_age_mode_selects_correct_direction(self):
        m=DirectionalHeads(1);m.realised_mode=1;m.directional_coefficient['on'][:]=.3;m.directional_coefficient['off'][:]=.1
        p=m.directional_forecast(Inputs(),{},[295],np.zeros((1,8)),{}, {},1,0,1)
        self.assertAlmostEqual(p[0,0],294.9)


if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from run_round2_history_signal import blend


class HistorySignalTests(unittest.TestCase):
    def test_prefix_forecasts_unchanged_by_future_components(self):
        rng=np.random.default_rng(73);public=290+rng.normal(size=(75,5,2));history=290+rng.normal(size=(75,2));ix=np.arange(1,76)
        a=blend(history,public,ix);changed=history.copy();changed[60:]+=5
        b=blend(changed,public,ix)
        np.testing.assert_array_equal(a['prediction'][:60],b['prediction'][:60])
        np.testing.assert_array_equal(a['weights'][:61],b['weights'][:61])

    def test_history_fallback_and_episode_reset(self):
        public=np.full((60,5,2),290.);history=np.full((60,2),291.);ix=np.arange(1,61)
        a=blend(history,public,ix);b=blend(history,public,ix)
        np.testing.assert_array_equal(a['prediction'][:48],history[:48])
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        np.testing.assert_array_equal(a['weights'],b['weights'])
        self.assertEqual(a['samples'][-1],59)


if __name__=='__main__':unittest.main()

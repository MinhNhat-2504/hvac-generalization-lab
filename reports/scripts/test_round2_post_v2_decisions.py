import unittest
from round2_post_v2_decisions import SafetyFallbackTracker,classify
class Tests(unittest.TestCase):
    def review(self,deltas,passed=False):
        return dict(passed=passed,cases=[dict(weather=f'{c}_{i}',reference=dict(loss=1.,comfort=.1),candidate=dict(loss=1+d/100,comfort=.1)) for c,d in zip(['atlanta','denver','fairbanks','phoenix','singapore'],deltas) for i in range(2)])
    def test_all_branches(self):
        self.assertEqual(classify(self.review([-2]*5,True))['branch'],'promising_all_screen_climates')
        self.assertEqual(classify(self.review([1]*5))['branch'],'no_climate_improvement')
        self.assertEqual(classify(self.review([-2,-3,5,4,-1]))['branch'],'heterogeneous')
        self.assertEqual(classify(self.review([-.5]*5))['branch'],'inconclusive')
    def test_missing_no_decision(self):self.assertEqual(classify(dict(cases=[]))['branch'],'incomplete')
    def test_fallback_only_after_closed_window(self):
        p=SafetyFallbackTracker()
        for i in range(48):self.assertFalse(p.observe(20,0,0,False,True))
        self.assertTrue(p.observe(7,1,0,False,False));p.reset();self.assertFalse(p.fallback)
    def test_partial_window_not_qualified(self):
        p=SafetyFallbackTracker()
        for _ in range(20):p.observe(20,0,0,False,True)
        self.assertFalse(p.observe(7,1,0,False,False))
if __name__=='__main__':unittest.main()

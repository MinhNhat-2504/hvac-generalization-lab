import unittest
from analyze_round2_structural_fp import proxy

class ProxyDiagnostics(unittest.TestCase):
    def test_plateau_and_direction(self):
        raw=[.06,.8,292.,315.,20.]
        self.assertEqual(proxy(raw,1.)['contrast'],0.)
        self.assertLess(proxy(raw,0.)['contrast'],0.)
    def test_sat_substitution_does_not_necessarily_fix(self):
        raw=[.0670682428546376,.1296287178993225,292.2880161695773,310.4457092285156,20.]
        old=proxy(raw,.13962870836257935);raw[2]=291.02994702048363
        self.assertGreater(proxy(raw,.13962870836257935)['contrast'],old['contrast'])
    def test_zero_flow_and_input_immutable(self):
        raw=[0.,.1,292.,310.,20.];copy=raw.copy()
        self.assertEqual(proxy(raw,.2)['contrast'],0.);self.assertEqual(raw,copy)

if __name__=='__main__':unittest.main()

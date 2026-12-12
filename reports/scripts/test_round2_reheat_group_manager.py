import unittest
import numpy as np
from round2_reheat_group_manager import SplitGroupManager


class ManagerTests(unittest.TestCase):
    def prepared(self,enabled=True):
        m=SplitGroupManager(3,cuts=(64,128),start=1,split_enabled=enabled)
        for i in range(1,64):
            v=float(i%2);m.receive([v,2*v,float(i%3)],i,True)
        return m

    def test_split_is_before_current_groups_are_exposed(self):
        m=self.prepared();r=m.receive([1.,2.,0.],64,True)
        self.assertIn([0,1],r['groups']);self.assertLess(r['latest_fit_origin'],64)
        r=m.receive([1.,5.,0.],65,True)
        self.assertTrue(r['alerts']);self.assertTrue(r['new_bans'])
        self.assertFalse(any(0 in g and 1 in g for g in r['groups']))

    def test_static_comparator_does_not_split(self):
        m=self.prepared(False);m.receive([1.,2.,0.],64,True);r=m.receive([1.,5.,0.],65,True)
        self.assertIn([0,1],r['groups']);self.assertTrue(r['alerts']);self.assertEqual(r['banned_pairs'],0)

    def test_reset_clears_history_and_bans(self):
        m=self.prepared();m.receive([1.,2.,0.],64,True);m.receive([1.,5.,0.],65,True);m.reset()
        self.assertFalse(m.banned.any());self.assertEqual(m.history,[]);self.assertIsNone(m.fit)

    def test_missing_support_falls_back_without_fitting_current(self):
        m=SplitGroupManager(3,cuts=(2,),start=1);m.receive([1,2,0],1,True)
        r=m.receive([1,2,0],2,True)
        self.assertFalse(r['active']);self.assertEqual(r['unresolved'],[0,1,2]);self.assertEqual(m.fit['past_rows'],1)

    def test_invalid_context_is_not_training_or_splitting(self):
        m=self.prepared();m.receive([1.,2.,0.],64,True);n=len(m.history)
        r=m.receive([1.,100.,0.],65,False)
        self.assertFalse(r['active']);self.assertEqual(n,len(m.history));self.assertFalse(m.banned.any())

    def test_past_groups_do_not_depend_on_future_inputs(self):
        a=self.prepared();b=self.prepared()
        self.assertEqual(a.receive([1,2,0],64,True),b.receive([1,2,0],64,True))
        a.receive([1,2,0],65,True);b.receive([1,30,0],65,True)
        self.assertEqual(a.fit,b.fit)

    def test_input_copy_and_time_guard(self):
        m=SplitGroupManager(3,start=1);v=np.array([1.,2.,0.]);m.receive(v,1,True);v[:]=99
        np.testing.assert_array_equal(m.history[0],[1,2,0])
        with self.assertRaises(ValueError):m.receive(v,1,True)

    def test_banned_pair_does_not_return_after_refit(self):
        m=self.prepared();m.receive([1.,2.,0.],64,True);m.receive([1.,5.,0.],65,True)
        for i in range(66,129):r=m.receive([float(i%2),2*float(i%2),float(i%3)],i,True)
        self.assertTrue(m.banned[0,1]);self.assertFalse(any(0 in g and 1 in g for g in r['groups']))


if __name__=='__main__':unittest.main()

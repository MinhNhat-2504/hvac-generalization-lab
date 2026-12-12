import unittest
import numpy as np
from round2_online_reheat import OnlineReheat
from round2_reheat_recorder import RecordedReheat,conditional_design


class RecorderTests(unittest.TestCase):
    def test_instrumented_learning_and_predictions_are_exact(self):
        a=OnlineReheat(2);b=RecordedReheat(2);rng=np.random.default_rng(21);temperature=np.array([291.,294.])
        for i in range(80):
            u=rng.normal(size=(2,3));heat=rng.uniform(size=(2,22));stratum=np.array([[1,1,2],[i%2,1,2]])
            fallback=np.array([.1,-.1])
            for l,r in zip(a.predict(u,heat,fallback),b.predict(u,heat,fallback)):np.testing.assert_array_equal(l,r)
            a.queue(temperature,u,heat,stratum,i);b.queue(temperature,u,heat,stratum,i)
            temperature=temperature+rng.normal(scale=.1,size=2);a.observe(temperature,i+1);b.observe(temperature,i+1)
            for name in ('gain','cov','loss','count','excited','delta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        self.assertEqual(b.records[-1]['label_index'],80)

    def test_record_is_a_copy_and_label_is_delayed(self):
        m=RecordedReheat(1);u=np.zeros((1,3));h=np.ones((1,22));t=np.array([290.])
        m.queue(t,u,h,np.array([[1,1,2]]),1)
        self.assertEqual(m.records[0]['label_index'],-1)
        h[:]=2;t[:]=0
        self.assertEqual(m.records[0]['dose'][0,0,3],1.)
        self.assertEqual(m.records[0]['temperature'][0],290.)

    def test_proportional_shapes_allow_gain_compensation(self):
        x=np.tile([-1.,1.],60);z=np.repeat([-1.,1.],60)
        r=conditional_design(np.column_stack([x,3*x]),z[:,None])
        self.assertEqual(r['residual_shape_rank'],1);self.assertEqual(r['proportional_residual_pairs'],1)

    def test_independent_shapes_and_missing_support(self):
        rng=np.random.default_rng(30);h=rng.normal(size=(120,3));x=rng.normal(size=(120,2))
        self.assertEqual(conditional_design(h,x)['residual_shape_rank'],3)
        self.assertEqual(conditional_design(h[:10],x[:10])['status'],'insufficient_rows')

    def test_opposite_shapes_are_not_positive_gain_equivalence(self):
        x=np.tile([-1.,1.],60);z=np.repeat([-1.,1.],60)
        self.assertEqual(conditional_design(np.column_stack([x,-x]),z[:,None])['proportional_residual_pairs'],0)


if __name__=='__main__':unittest.main()

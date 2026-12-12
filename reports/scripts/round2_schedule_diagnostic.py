"""Exact signed computational decomposition; not causal attribution of MAE."""
import numpy as np


def response_drift(oldref,old,newref,new,gain):
    def a(trace,key):return np.asarray(trace[key],dtype=float)
    channels=np.sum(a(new,'contributions')-a(newref,'contributions')-a(old,'contributions')+a(oldref,'contributions'),axis=0)
    shifted=np.sum((a(new,'same_reference_u')-a(newref,'same_reference_u')-a(old,'same_reference_u')+a(oldref,'same_reference_u'))*np.asarray(gain)[None,:,:],axis=0)
    endpoint=(a(new,'path')[-1]-a(newref,'path')[-1])-(a(old,'path')[-1]-a(oldref,'path')[-1])
    if not np.allclose(channels.sum(axis=1),endpoint,rtol=0,atol=3e-12):raise ValueError('Signed contrast drift does not close')
    return dict(channels=channels,shifted_reference=shifted,recursive_feedback=channels-shifted,endpoint=endpoint)

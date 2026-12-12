"""Additional causal-input audit, leaves the locked model/protocol unchanged."""
import unittest
import numpy as np
from run_round2_thermal_residual import design,read,CASES
from round2_thermal_residual import ThermalResidual,arrival_projection


def replay(trace,h,s,p):
    b,u,regime,guard=design(trace,h,s);model=ThermalResidual(p.shape[-1]);out=[]
    for k,index in enumerate(h['index']):
        model.observe(p[k,0],int(index));value,_=model.predict(b[k],u[k],regime[k],p[k,3],h['predictions'][k,3])
        out.append(arrival_projection(value[None,:],h['predictions'][k,3],h['predictions'][k,1],[guard[k]])[0])
        model.queue(b[k],u[k],regime[k],p[k,3],np.full(p.shape[-1],not guard[k]),int(index))
    return np.asarray(out)


class IntegrationTests(unittest.TestCase):
    def test_future_mode_and_heat_inputs_do_not_change_past_design(self):
        key='__'.join(CASES[3]);t=read('thermal_inputs',key);h=read('history_background',key);s=read('schedule_forcing',key)
        original=design(t,h,s);t['dose'][600:]+=1;t['stratum'][600:,:,0]=1-t['stratum'][600:,:,0]
        s['mode'][600:]=1-s['mode'][600:];s['age_mode'][600:]=1-s['age_mode'][600:]
        changed=design(t,h,s)
        for a,b in zip(original,changed):np.testing.assert_array_equal(a[:600],b[:600])

    def test_full_four_case_predictor_prefix_invariant_to_future_inputs(self):
        for case in CASES:
            key='__'.join(case);t=read('thermal_inputs',key);h=read('history_background',key);s=read('schedule_forcing',key);p=read('online_reheat',key)['predictions'][:881]
            original=replay(t,h,s,p)
            t['dose'][600:]*=1.1;h['features'][600:]*=1.1;p[600:]+=1;h['predictions'][600:]+=1
            s['mode'][600:]=1-s['mode'][600:];s['age_mode'][600:]=1-s['age_mode'][600:]
            changed=replay(t,h,s,p)
            np.testing.assert_array_equal(original[:600],changed[:600])


if __name__=='__main__':unittest.main()

"""Independent public feature-contract checks; no rollout/model selection."""
import unittest
from types import SimpleNamespace
import numpy as np
from round2_online_reheat import public_inputs


class PublicInputTests(unittest.TestCase):
    def setup_frame(self):
        zone={'supply_air_damper_percentage_command':3,'reheat_valve_percentage_command':4}
        c=dict(run_discrete_idx=0,temp_idx=0,pressure_idx=1,recirc_idx=2,zones=[('VAV_1',0,zone)])
        b=SimpleNamespace(water_pressure_idx=5,damper_floor=.1,flow_design_pressure_pa=1.,
            native=lambda norm,value:value,native_pressure=lambda h,value:1.)
        e=SimpleNamespace(base=b,norms={'differential_pressure_setpoint':{}},zones=[('VAV_1',0,zone,c)])
        context=dict(water=323.,occupants=2.,handlers=[dict(ctrl=c,h=0,positions=[0],satnorm={},recircnorm={},outside=280.,maximum=np.array([.1]),capacity=1.)])
        action=dict(continuous_action=np.array([285.,0.,0.,1.,0.,.5]),discrete_action=np.array([1,0]))
        return e,context,action

    def test_missing_water_sensor_is_rejected(self):
        e,c,a=self.setup_frame();c['water']=None
        with self.assertRaises(ValueError):public_inputs(e,c,np.array([295.]),a)

    def test_no_heat_without_airflow_even_if_valve_is_open(self):
        e,c,a=self.setup_frame();a['discrete_action'][0]=0
        _,heat,_=public_inputs(e,c,np.array([295.]),a)
        self.assertFalse(heat.any())

    def test_hot_water_run_flag_does_not_discard_stored_heat(self):
        e,c,a=self.setup_frame();_,heat,_=public_inputs(e,c,np.array([295.]),a)
        self.assertTrue((heat>0).all())
        a['discrete_action'][1]=1;_,other,_=public_inputs(e,c,np.array([295.]),a)
        np.testing.assert_array_equal(heat,other)

    def test_closed_valve_zero_and_input_immutability(self):
        e,c,a=self.setup_frame();before=a['continuous_action'].copy();public_inputs(e,c,np.array([295.]),a)
        np.testing.assert_array_equal(a['continuous_action'],before)
        a['continuous_action'][4]=-1;_,heat,_=public_inputs(e,c,np.array([295.]),a)
        self.assertFalse(heat.any())


if __name__=='__main__':unittest.main()

import unittest
from round2_saturating_reheat import coil_heat_w


class SaturatingReheatTests(unittest.TestCase):
    def inputs(self,**kw):
        args=dict(air_flow_m3s=.05,supply_air_k=285.,water_k=323.,
                  valve_fraction=.2,pressure_bar=.5,total_valve_kv=1.,
                  valve_kv=.1,header_resistance=0.,discharge_limit_k=308.15)
        args.update(kw)
        return args

    def test_zero_air_and_closed_valve(self):
        self.assertEqual(coil_heat_w(**self.inputs(air_flow_m3s=0)),0.)
        self.assertEqual(coil_heat_w(**self.inputs(valve_fraction=0)),0.)

    def test_flat_neighborhood_and_large_closure(self):
        a=self.inputs(valve_kv=1.)
        q=coil_heat_w(**a)
        self.assertGreater(q,0)
        for v in (.3,.4):
            self.assertAlmostEqual(coil_heat_w(**dict(a,valve_fraction=v)),q)
        self.assertEqual(coil_heat_w(**dict(a,valve_fraction=0)),0.)

    def test_pressure_and_header_change_water_limited_response(self):
        a=self.inputs(valve_kv=.01)
        q=coil_heat_w(**a)
        self.assertAlmostEqual(coil_heat_w(**dict(a,pressure_bar=2.)),2*q)
        self.assertLess(coil_heat_w(**dict(a,header_resistance=1.)),q)

    def test_cold_water_is_signed_and_hot_inlet_has_no_heating_headroom(self):
        self.assertLess(coil_heat_w(**self.inputs(water_k=280.)),0)
        self.assertEqual(coil_heat_w(**self.inputs(supply_air_k=310.)),0.)

    def test_unknown_parameters_do_not_silently_take_source_defaults(self):
        a=self.inputs();del a['valve_kv']
        with self.assertRaises(TypeError):coil_heat_w(**a)
        with self.assertRaises(ValueError):coil_heat_w(**self.inputs(pressure_bar=float('nan')))
        with self.assertRaises(ValueError):coil_heat_w(**self.inputs(total_valve_kv=0.))

    def test_same_observations_do_not_identify_unknown_kv(self):
        a=self.inputs(total_valve_kv=.2,valve_kv=.01)
        b=dict(a,valve_kv=1.,total_valve_kv=20.)
        self.assertGreater(coil_heat_w(**b),10*coil_heat_w(**a))


if __name__=='__main__':unittest.main()

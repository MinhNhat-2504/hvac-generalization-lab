import math
from types import SimpleNamespace as N
import unittest
from diagnose_round2_delivered_flow import comfort_sides,flow_audit


class Reward:
    _max_productivity_personhour_usd=300.
    _min_productivity_personhour_usd=0.
    def _get_zone_productivity_reward(self,low,high,t,dt,occ):
        deviation=max(0.,low-t,t-high)
        shortfall=deviation/5 if deviation<=5 else 1+((deviation-5)/5)**2
        return 300*(1-shortfall)*occ*dt/3600


class AuditTests(unittest.TestCase):
    def test_mixed_sides_occupancy_and_unbounded_penalty(self):
        def zone(t,n):return N(zone_air_temperature=t,heating_setpoint_temperature=295.,cooling_setpoint_temperature=299.,average_occupancy=n,air_flow_rate=.2)
        sides,rooms=comfort_sides({'cold':zone(294,2),'hot':zone(309,1),'empty':zone(250,0),'inside':zone(297,1)},Reward(),300)
        self.assertAlmostEqual(sides['cold'],.6*.2*2/4)
        self.assertAlmostEqual(sides['hot'],.6*2/4)
        self.assertEqual(rooms['empty']['comfort_cost'],0)
        self.assertEqual(rooms['inside']['comfort_cost'],0)

    def test_off_floor_is_not_delivered_heat_transfer(self):
        f=flow_audit(.1,1e-5,1e-5,1.,0.,2.)
        self.assertEqual(f['thermal_delivered_m3s'],0)

    def test_cap_ratio_and_tampered_flow(self):
        f=flow_audit(2.,2.,1.,.5,.5,4.)
        self.assertEqual(f['thermal_delivered_m3s'],1)
        with self.assertRaises(ValueError):flow_audit(2.,2.,1.1,.5,.5,4.)

    def test_empty_building(self):
        self.assertEqual(comfort_sides({},Reward(),300),({'cold':0.,'hot':0.},{}))

    def test_nonzero_minimum_productivity_normalization(self):
        rf=Reward();rf._min_productivity_personhour_usd=150.
        z=N(zone_air_temperature=294.,heating_setpoint_temperature=295.,cooling_setpoint_temperature=299.,average_occupancy=1.,air_flow_rate=.2)
        sides,_=comfort_sides({'room':z},rf,300)
        self.assertAlmostEqual(sides['cold'],.24)


if __name__=='__main__':unittest.main()

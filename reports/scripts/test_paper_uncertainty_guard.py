"""Information timing, exact veto boundary, reset and forecast ablations."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper_uncertainty_guard import UncertaintyGuard

class Base:
    def __init__(self):
        norm=dict(min_native_value=200.,max_native_value=2000.,min_normalized_value=-1.,max_normalized_value=1.)
        self.metadata={'action_normalization_metadata':{'supply_air_temperature_setpoint':dict(norm,min_native_value=280.,max_native_value=300.),'supply_air_static_pressure_setpoint':norm}}
        self.ahu_controllers=[dict(ahu_id='a',run_discrete_idx=0,temp_idx=0,pressure_idx=1,oat_idx=1,zones=[('z',0,dict(supply_air_damper_percentage_command=2,reheat_valve_percentage_command=3))])]
        self.water_discrete_idx=1
        self.occupancy_idx=2
        self._comfort_band=(294.,297.)
        self.active=True
        self.n=0
    def _denormalize_zone_temp(self,x):return float(x)
    def _in_pi_window(self,obs):return self.active
    def get_action(self,obs):
        self.n+=1
        self.last_before_lift_action=dict(continuous_action=np.array([0.,.2,.4,-1.],dtype=np.float32),discrete_action=np.array([1,0]))
        full={k:v.copy() for k,v in self.last_before_lift_action.items()}
        full['continuous_action'][:3]=[-.2,0.,.2]
        return full
    def reset(self):self.n=0

class GuardTests(unittest.TestCase):
    def test_disabled_exact_and_base_called_once(self):
        base=Base();guard=UncertaintyGuard(base,'disabled');other=Base()
        for i in range(300):
            obs=np.array([295.+i*.001,300.,1.])
            action=guard.get_action(obs);expected=other.get_action(obs)
            for k in action:np.testing.assert_array_equal(action[k],expected[k])
        self.assertEqual(base.n,300);self.assertEqual(guard.vetoes,0)

    def test_training_waits_for_next_observation_and_previous_applied_command(self):
        guard=UncertaintyGuard(Base())
        obs=np.array([295.,300.,1.])
        first=guard.get_action(obs)
        self.assertEqual(guard.model.count,0)
        guard.get_action(obs+np.array([.1,0,0]))
        self.assertEqual(guard.model.count,0)
        pending=guard.pending_features.copy()
        np.testing.assert_allclose(pending,guard.features(np.array([295.1]),np.array([.1]),obs+np.array([.1,0,0]),first))
        guard.get_action(obs+np.array([.2,0,0]))
        self.assertEqual(guard.model.count,1)

    def test_warmup_uses_exact_same_step_fallback_and_copy(self):
        guard=UncertaintyGuard(Base());a=guard.get_action(np.array([295.,300.,1.]))
        for k in a:np.testing.assert_array_equal(a[k],guard.base.last_before_lift_action[k])
        a['continuous_action'][0]=.9
        self.assertEqual(guard.base.last_before_lift_action['continuous_action'][0],0)
        self.assertEqual(guard.warmup_vetoes,1)

    def test_unoccupied_outside_window_does_not_veto(self):
        base=Base();base.active=False;guard=UncertaintyGuard(base)
        a=guard.get_action(np.array([299.,300.,0.]))
        self.assertEqual(guard.vetoes,0);self.assertAlmostEqual(a['continuous_action'][0],-.2)

    def test_threshold_trigger_and_nontrigger(self):
        p=UncertaintyGuard(Base(),'threshold')
        p.get_action(np.array([295.,300.,1.]));self.assertEqual(p.vetoes,0)
        p.get_action(np.array([297.,300.,1.]));self.assertEqual(p.vetoes,1)

    def test_learned_gate_requires_both_risk_and_relative_benefit(self):
        p=UncertaintyGuard(Base());p.calls=300
        p.errors.extend([np.array([.01]) for _ in range(48)])
        p.previous_action=Base().get_action(None)
        with patch.object(p,'risk',side_effect=[.3,.1]):
            p.get_action(np.array([295.,300.,1.]));self.assertEqual(p.vetoes,1)
        with patch.object(p,'risk',side_effect=[.3,.4]):
            p.get_action(np.array([295.,300.,1.]));self.assertEqual(p.vetoes,1)

    def test_radius_is_past_only_and_reset_erases_all(self):
        p=UncertaintyGuard(Base());self.assertIsNone(p.radius())
        for _ in range(300):p.get_action(np.array([295.,300.,1.]))
        self.assertGreater(p.model.count,0);self.assertGreater(len(p.errors),0)
        self.assertGreaterEqual(p.radius()[0],.03)
        p.reset();self.assertEqual(p.calls,0);self.assertEqual(p.model.count,0)
        self.assertEqual(len(p.errors),0);self.assertIsNone(p.previous_action)
        self.assertEqual(p.vetoes,0);self.assertEqual(p.zone_checks,0)

    def test_nonfinite_observation_rejected(self):
        with self.assertRaises(ValueError):UncertaintyGuard(Base()).get_action(np.array([np.nan,300.,1.]))

if __name__=='__main__':unittest.main()

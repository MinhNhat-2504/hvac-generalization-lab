"""Locked guard candidates on top of the unchanged public elreyleon controller (designed 2026-12-08).

Designed from the release audit (release_audit_20261208) and three zone replays; written before any rollout of
these candidates. Each candidate is a subclass of the reviewed notebook's SubmissionPolicy; the notebook is not edited.

M1  adaptive comfort price per air handler. While the building is occupied, if any non-released zone of an AHU
    reads more than PRICE_TRIGGER_K outside the comfort band, that AHU's comfort price (COMFORT_W_PER_K) is
    multiplied by PRICE_UP (cap PRICE_CAP); on an occupied step without such a miss it decays by PRICE_DOWN
    (floor 1). Unoccupied steps hold it. Motivation: on P5 atlanta_4 the dispatch knowingly accepted ~0.8 K misses
    in two ~1000 m2 zones every occupied hour (shortfall it priced as cheaper than chiller energy).
R1  release width cap: a released zone's band is widened by at most RELEASE_CAP_K (instead of 7.1 K cold /
    10.5 K warm), bounding the cost of a false release.
R2  confirm-before-release: a newly released zone is held in its normal band for CONFIRM_STEPS steps; it is released
    only if its learned disturbance load dropped by at least CONFIRM_FRACTION * PERSON_W per credited departure
    relative to the load before the departure; otherwise it is vetoed until the day's departures reset.
"""
from collections import deque

import numpy as np

PRICE_TRIGGER_K = 0.15
PRICE_UP = 1.05
PRICE_DOWN = 0.995
PRICE_CAP = 8.0
RELEASE_CAP_K = 2.0
CONFIRM_STEPS = 6
CONFIRM_FRACTION = 0.5

VARIANTS = {'g_m1': ('M1',), 'g_m1_r1': ('M1', 'R1'), 'g_m1_r2': ('M1', 'R2')}


def make(base, parts):
    parts = tuple(parts)
    assert set(parts) <= {'M1', 'R1', 'R2'}

    class Guarded(base):
        GUARD_PARTS = parts

        # ---------------------------------------------------------------- R1
        def _set_constants(self, values):
            super()._set_constants(values)
            if 'R1' in parts:
                self.OCC_RELEASE_COLD = min(float(values['OCC_RELEASE_COLD']), RELEASE_CAP_K)
                self.OCC_RELEASE_WARM = min(float(values['OCC_RELEASE_WARM']), RELEASE_CAP_K)

        def reset(self):
            super().reset()
            n = self.nz
            self.price_scale = np.ones(len(self.members))
            self.guard_stats = dict(price_up_steps=0, max_price_scale=1.0, pending=0, confirmed=0, vetoed=0)
            self.load_history = deque(maxlen=4)
            self.pending = {}
            self.confirmed = np.zeros(n, dtype=bool)
            self.vetoed = np.zeros(n, dtype=bool)

        # ---------------------------------------------------------------- M1
        def _decide(self, obs):
            if 'M1' in parts:
                self._update_price(np.asarray(obs, dtype=float).reshape(-1))
            if 'R2' in parts and getattr(self, 'load', None) is not None:
                self.load_history.append(np.array(self.load, dtype=float))
            return super()._decide(obs)

        def _update_price(self, obs):
            if self.now_col is None or self.count_col is None:
                return
            now = bool(obs[self.now_col] > 0.5)
            count = float(obs[self.count_col])
            if not (now and np.isfinite(count) and count > 0.0):
                return
            reading = self._zone_temperatures(obs)
            miss = np.maximum(np.maximum(self.comfort[0] - reading, reading - self.comfort[1]), 0.0)
            miss = np.where(np.isfinite(miss) & ~self.released, miss, 0.0)
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                if float(np.max(miss[group])) > PRICE_TRIGGER_K:
                    self.price_scale[a] = min(PRICE_CAP, self.price_scale[a] * PRICE_UP)
                    self.guard_stats['price_up_steps'] += 1
                else:
                    self.price_scale[a] = max(1.0, self.price_scale[a] * PRICE_DOWN)
            self.guard_stats['max_price_scale'] = max(self.guard_stats['max_price_scale'],
                                                      float(np.max(self.price_scale)))

        def _dispatch(self, group, *args, **kwargs):
            if 'M1' not in parts:
                return super()._dispatch(group, *args, **kwargs)
            scale = 1.0
            for a, g in enumerate(self.members):
                if g is group:
                    scale = float(self.price_scale[a])
                    break
            own = 'COMFORT_W_PER_K' in vars(self)
            saved = vars(self).get('COMFORT_W_PER_K')
            base_price = self.COMFORT_W_PER_K
            self.COMFORT_W_PER_K = base_price * scale
            try:
                return super()._dispatch(group, *args, **kwargs)
            finally:
                if own:
                    self.COMFORT_W_PER_K = saved
                else:
                    del self.COMFORT_W_PER_K

        # ---------------------------------------------------------------- R2
        def _sense(self, obs):
            if 'R2' not in parts:
                return super()._sense(obs)
            before = self.released.copy()
            super()._sense(obs)
            if not np.any(self.departures):
                self.pending.clear()
                self.confirmed[:] = False
                self.vetoed[:] = False
                return
            new = self.released & ~before & ~self.confirmed & ~self.vetoed & ~np.isin(
                np.arange(self.nz), list(self.pending))
            reference = self.load_history[0] if self.load_history else np.array(self.load, dtype=float)
            for j in np.flatnonzero(new):
                self.pending[int(j)] = (self.k, float(reference[j]), int(self.departures[j]))
                self.guard_stats['pending'] += 1
            for j, (start, ref, credit) in list(self.pending.items()):
                if self.k - start < CONFIRM_STEPS:
                    continue
                recent = float(np.mean([h[j] for h in list(self.load_history)[-3:]])) if self.load_history else ref
                if ref - recent >= CONFIRM_FRACTION * self.PERSON_W * max(credit, 1):
                    self.confirmed[j] = True
                    self.guard_stats['confirmed'] += 1
                else:
                    self.vetoed[j] = True
                    self.guard_stats['vetoed'] += 1
                del self.pending[j]
            self.released &= self.confirmed

        def experiment_diagnostics(self):
            out = super().experiment_diagnostics() if hasattr(super(), 'experiment_diagnostics') else {}
            return {**out, **{f'guard_{k}': v for k, v in self.guard_stats.items()}}

    Guarded.__name__ = Guarded.__qualname__ = 'Guarded_' + '_'.join(parts)
    return Guarded

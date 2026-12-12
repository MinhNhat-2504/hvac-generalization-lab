"""R3: deferred release without the load test (designed 2026-12-09 from the R2 decision diagnostic, before any R3 rollout).

Diagnostic (experiments/round2/r2_decisions_20261209, 8 dev cases, exact parity): R2's load test did not separate
occupied from empty candidates (5 of 7 occupied candidates passed with 260-919 W drops; 561 of 1,522 empty ones were
vetoed). The protection came from R2's deferral: a zone that passes re-enters the release set only at the next
credited departure in the building. R3 keeps exactly that deferral and drops the test: every candidate 'passes'
after CONFIRM_STEPS. Built on elreyleon_guards.make (unchanged); M1 unchanged.
"""
import numpy as np

import elreyleon_guards as guards


def make(base):
    parent = guards.make(base, ('M1', 'R2'))

    class GuardedR3(parent):
        GUARD_PARTS = ('M1', 'R3')

        def _sense(self, obs):
            before = self.released.copy()
            base._sense(self, obs)  # the notebook's own sensing (skip R2's load test)
            if not np.any(self.departures):
                self.pending.clear()
                self.confirmed[:] = False
                self.vetoed[:] = False
                return
            new = self.released & ~before & ~self.confirmed & ~np.isin(np.arange(self.nz), list(self.pending))
            for j in np.flatnonzero(new):
                self.pending[int(j)] = (self.k, 0.0, int(self.departures[j]))
                self.guard_stats['pending'] += 1
            for j, (start, _, _) in list(self.pending.items()):
                if self.k - start >= guards.CONFIRM_STEPS:
                    self.confirmed[j] = True
                    self.guard_stats['confirmed'] += 1
                    del self.pending[j]
            self.released &= self.confirmed

    GuardedR3.__name__ = GuardedR3.__qualname__ = 'Guarded_M1_R3'
    return GuardedR3

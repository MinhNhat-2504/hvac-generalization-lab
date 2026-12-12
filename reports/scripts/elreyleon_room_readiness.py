"""Fixed readiness intervention on top of the frozen M1+R2 controller."""
import numpy as np
import elreyleon_guards as guards

READY_MARGIN_K = 0.15
PRESTART_HOURS = 1.0
OCCUPIED_HOURS = 1.0


def make(base, enabled=True):
    parent = guards.make(base, ("M1", "R2"))

    class ReadyRooms(parent):
        def reset(self):
            super().reset()
            self.readiness_stats = dict(steps=0, zone_steps=0, prestart_steps=0)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not enabled:
                return low, high, now, engaged
            elapsed = (hour - self.day_start) % 24.0
            before = not now and self._hours_to_start(hour, day) <= PRESTART_HOURS
            arrival = now and elapsed < OCCUPIED_HOURS
            if not (before or arrival):
                return low, high, now, engaged
            target = max(self.comfort[0] + 0.25, self.comfort[1] - READY_MARGIN_K)
            eligible = np.isfinite(estimate) & (estimate > target) & ~self.released
            revised = np.maximum(low + 0.25, np.minimum(high, target))
            changed = eligible & (revised < high)
            if not np.any(changed):
                return low, high, now, engaged
            high = np.where(changed, revised, high)
            self.readiness_stats["steps"] += 1
            self.readiness_stats["zone_steps"] += int(changed.sum())
            self.readiness_stats["prestart_steps"] += int(before)
            return low, high, now, True

    ReadyRooms.__name__ = ReadyRooms.__qualname__ = "Guarded_R2_ReadyRooms"
    return ReadyRooms

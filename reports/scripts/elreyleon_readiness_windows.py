"""Disable one readiness window while preserving the frozen combined implementation."""
import elreyleon_room_readiness as combined

ARMS = ("first_hour_only", "prestart_only")


def make(base, arm):
    if arm == "off":
        return combined.make(base, enabled=False)
    if arm == "both":
        return combined.make(base)
    if arm not in ARMS:
        raise ValueError(f"Unknown readiness arm {arm}")
    parent = combined.make(base)
    r2_parent = parent.__bases__[0]

    class WindowReadiness(parent):
        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > .5) if self.now_col is not None else self.day_start <= hour < self.day_end
            window_enabled = now if arm == "first_hour_only" else not now
            if window_enabled:
                return super()._targets(obs, estimate, hour, day)
            # Bypass only the readiness override, preserving the frozen R2 target function.
            return r2_parent._targets(self, obs, estimate, hour, day)

    WindowReadiness.__name__ = WindowReadiness.__qualname__ = "Ready_" + arm
    return WindowReadiness

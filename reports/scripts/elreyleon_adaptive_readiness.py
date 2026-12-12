"""Per-room prestart feedback, on top of frozen M1+R2."""
import numpy as np
import elreyleon_guards as guards

READY_MARGIN_K = .15
PRESTART_HOURS = 1.
OCCUPIED_HOURS = 1.
MIN_LEAD_MINUTES = 30.
MAX_LEAD_MINUTES = 120.
LATE_INCREMENT_MINUTES = 10.
EARLY_DECREMENT_MINUTES = 5.
FEEDBACK_DEADBAND_K = .15


def make(base, enabled=True):
    parent = guards.make(base, ("M1","R2"))

    class AdaptiveReady(parent):
        def reset(self):
            super().reset()
            self.room_lead_minutes = np.full(self.nz,60.)
            self.feedback_day = None
            self.readiness_stats = dict(steps=0,zone_steps=0,prestart_steps=0,
                                        feedback_days=0,lead_increases=0,lead_decreases=0)

        def _targets(self, obs, estimate, hour, day):
            low,high,now,engaged = super()._targets(obs,estimate,hour,day)
            if not enabled:
                return low,high,now,engaged
            target = max(self.comfort[0]+.25,self.comfort[1]-READY_MARGIN_K)
            elapsed = (hour-self.day_start)%24.
            arrival = now and elapsed<OCCUPIED_HOURS
            count = float(obs[self.count_col]) if self.count_col is not None else 0.
            # Episode-relative day is sufficient for the once-per-day update. The
            # current room schedule is still determined by the public clock.
            episode_day = int(self.k)//288
            if arrival and np.isfinite(count) and count>0 and self.feedback_day!=episode_day:
                finite = np.isfinite(estimate)
                late = finite & (estimate>target+FEEDBACK_DEADBAND_K)
                early = finite & (estimate<target-FEEDBACK_DEADBAND_K)
                delta = np.where(late,LATE_INCREMENT_MINUTES,
                                 np.where(early,-EARLY_DECREMENT_MINUTES,0.))
                self.room_lead_minutes = np.clip(self.room_lead_minutes+delta,
                                                MIN_LEAD_MINUTES,MAX_LEAD_MINUTES)
                self.feedback_day = episode_day
                self.readiness_stats["feedback_days"] += 1
                self.readiness_stats["lead_increases"] += int(late.sum())
                self.readiness_stats["lead_decreases"] += int(early.sum())
            wait = self._hours_to_start(hour,day)
            before = (not now) & (wait<=self.room_lead_minutes/60.)
            eligible = np.isfinite(estimate) & (estimate>target) & ~self.released
            eligible &= before | arrival
            revised = np.maximum(low+.25,np.minimum(high,target))
            changed = eligible & (revised<high)
            if not np.any(changed):
                return low,high,now,engaged
            high = np.where(changed,revised,high)
            self.readiness_stats["steps"] += 1
            self.readiness_stats["zone_steps"] += int(changed.sum())
            self.readiness_stats["prestart_steps"] += int(not now)
            return low,high,now,True

    AdaptiveReady.__name__ = AdaptiveReady.__qualname__ = "Guarded_R2_AdaptiveReadiness"
    return AdaptiveReady

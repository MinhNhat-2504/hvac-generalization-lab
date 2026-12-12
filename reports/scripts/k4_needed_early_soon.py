"""K4-2 candidate: 'needed early soon' = K4-1 early soon, applied only after a cold arrival.

K4-1 (k4_early_soon_20261207, failed its locked gate) cut Fairbanks comfort loss but cost energy where arrivals were
already comfortable (Atlanta +3.82%). K4-2 adds one locked condition: the next working morning gets the early flag only
if, ARRIVAL_CHECK_STEPS after the most recent comfort-window start, at least COLD_FRACTION of zones were below the
lower comfort bound. The first morning of an episode uses the unchanged base behaviour. Constants are fixed before any
K4-2 rollout: 30 min (6 steps) and one quarter of zones, with a 0 K margin (the comfort bound itself).

Original K4-1 description follows.

K4-1 candidate: 'early soon' wrapper around the frozen public hot_loop_full SubmissionPolicy.

Diagnosis (hot_loop_transfer_20261207/fairbanks_hour_device.csv): in cold weather hot_loop_full's occupied comfort
loss is concentrated at 06-09 h, i.e. the building is still cold at arrival. Its whole pre-occupancy machinery
(precondition ramp, heating plan, hot-water/pump readiness) is keyed on the public `comfort_mode_soon` flag, which the
simulator raises exactly 60 minutes before the comfort window.

Change: on days predicted to have a comfort window, raise the flag seen by the unchanged policy EXTRA_HOURS earlier.
Nothing else is modified. EXTRA_HOURS = 2 gives a 3 h total lead, equal to V12's initial 36-step recovery lead; it is
fixed before any rollout and not tuned.

Clock handling uses public observations only:
- hour h: notebook's own decoding of hod_sin/cos (fractional hours); day d: dow_sin/cos rounded to 0..6.
- expected soon-rise hour: learned as the latest observed 0->1 rise of comfort_mode_soon outside comfort mode; prior
  morning_start_hour - 1.
- working day: per decoded day, the last two observations (rise seen, or no rise by expected + 0.5 h), one per day.
  Prior Mon-Fri (d<5). A day flips to non-working only after two consecutive non-working observations, so a single
  holiday costs one wasted early start but does not disable the same weekday afterwards; one observed rise makes a day
  a working day.
"""
import math

import numpy as np

EXTRA_HOURS = 2.0
ARRIVAL_CHECK_STEPS = 6
COLD_FRACTION = 0.25


def make_early_soon(base):
    class EarlySoonPolicy(base):
        name = 'k4_needed_early_soon_2h'

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            names = list(building_meta_data['observation_field_names'])
            idx = {n: i for i, n in enumerate(names)}
            self._es_now = idx['comfort_mode_now']
            self._es_soon = idx['comfort_mode_soon']
            self._es_hod = (idx['hod_sin_000'], idx['hod_cos_000'])
            self._es_dow = (idx['dow_sin_000'], idx['dow_cos_000'])
            self._es_expected = (float(building_meta_data.get('morning_start_hour', 6)) - 1.0) % 24.0
            self._es_workday = {}
            self._es_prev_soon = False
            self._es_day = None
            self._es_rose_today = False
            self._es_marked_today = False
            self.early_soon_steps = 0
            self._es_needed = False
            self._es_now_steps = 0
            self.cold_arrivals = 0
            self.arrival_checks = 0

        def _es_clock(self, obs):
            s, c = self._es_hod
            hour = (math.atan2(float(obs[s]), float(obs[c])) % (2.0 * math.pi)) * 12.0 / math.pi
            s, c = self._es_dow
            day = int(round((math.atan2(float(obs[s]), float(obs[c])) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7
            return hour, day

        def get_action(self, obs):
            now = float(obs[self._es_now]) > 0.5
            soon = float(obs[self._es_soon]) > 0.5
            hour, day = self._es_clock(obs)
            if day != self._es_day:
                self._es_day, self._es_rose_today, self._es_marked_today = day, False, False
            if soon and not self._es_prev_soon and not now:
                self._es_expected = hour
                self._es_rose_today = True
                if not self._es_marked_today:
                    self._es_workday[day] = (self._es_workday.get(day, []) + [True])[-2:]
                    self._es_marked_today = True
            elif (not self._es_rose_today and not self._es_marked_today and self._es_expected + 1.0 < 24.0
                  and self._es_expected + 0.5 <= hour < self._es_expected + 1.0 and not soon and not now):
                self._es_workday[day] = (self._es_workday.get(day, []) + [False])[-2:]
                self._es_marked_today = True
            self._es_prev_soon = soon
            self._es_now_steps = self._es_now_steps + 1 if now else 0
            if self._es_now_steps == ARRIVAL_CHECK_STEPS:
                temperature = np.asarray(self._zone_temperatures(obs), dtype=float)
                cold = float(np.mean(temperature < self.comfort_band[0])) if temperature.size else 0.0
                self._es_needed = cold >= COLD_FRACTION
                self.arrival_checks += 1
                self.cold_arrivals += int(self._es_needed)
            if not now and not soon and self._es_needed:
                remaining = (self._es_expected - hour) % 24.0
                if 0.0 < remaining <= EXTRA_HOURS:
                    target = day if hour + remaining < 24.0 else (day + 1) % 7
                    history = self._es_workday.get(target, [])
                    working = any(history) if len(history) >= 2 else (target < 5 or any(history))
                    if working:
                        obs = np.array(obs, copy=True)
                        obs[self._es_soon] = 1.0
                        self.early_soon_steps += 1
            return super().get_action(obs)

    EarlySoonPolicy.__name__ = EarlySoonPolicy.__qualname__ = 'EarlySoonPolicy'
    return EarlySoonPolicy

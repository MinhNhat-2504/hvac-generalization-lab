"""Experimental same-step allocation veto, not a certified safety filter.

One-step sensor-age convention is inherited from the audited online baseline.
Only public observations and actually applied commands train the model.
"""
from collections import deque
import time
import numpy as np
from paper_predictive_baseline import PredictiveSupervisor


class UncertaintyGuard(PredictiveSupervisor):
    def __init__(self, base, mode='uncertainty'):
        if mode not in ('disabled', 'threshold', 'uncertainty'):
            raise ValueError('unknown guard mode')
        self.mode = mode
        super().__init__(base, horizon=6, effort_weight=.001, enabled=False)

    def reset_model(self):
        super().reset_model()
        self.errors = deque(maxlen=128)
        self.vetoes = 0
        self.protected_calls = 0
        self.warmup_vetoes = 0
        self.prediction_checks = 0
        self.covered_zone_checks = 0
        self.zone_checks = 0
        self.predicted_zone_checks = 0
        self.outside_band_zone_checks = 0
        self.width_sum = 0.
        self.last_decision = {}

    def radius(self):
        # An empirical envelope, not a calibrated confidence interval.
        if len(self.errors) < 48:
            return None
        return np.maximum(.03, np.quantile(np.asarray(self.errors), .95, axis=0))

    def risk(self, temperature, trend, obs, candidate, radius):
        predicted = temperature.copy()
        step_trend = trend.copy()
        low, high = self.base._comfort_band
        worst = 0.
        # Pending prior command propagates the aged sensor once, followed by
        # six constant candidate steps. h*radius is heuristic error accumulation.
        for h in range(7):
            command = self.previous_action if h == 0 else candidate
            delta = self.model.predict(self.features(predicted, step_trend, obs, command))
            predicted += delta
            step_trend = delta
            width = (h + 1) * radius
            violation = np.maximum(np.maximum(low - (predicted - width),
                                               predicted + width - high), 0.)
            worst = max(worst, float(np.max(violation)))
        return worst

    def get_action(self, obs):
        started = time.perf_counter()
        temp = self._temperatures(obs)
        if not np.all(np.isfinite(temp)):
            raise ValueError('nonfinite public room temperature')
        trend = np.zeros_like(temp) if self.previous_temperature is None else temp - self.previous_temperature
        if self.pending_features is not None:
            predicted = self.model.predict(self.pending_features)
            error = np.abs(trend - predicted)
            prior_radius = self.radius()
            if prior_radius is not None:
                self.prediction_checks += 1
                self.covered_zone_checks += int(np.sum(error <= prior_radius))
                self.zone_checks += len(temp)
                self.width_sum += float(prior_radius.sum())
            self.errors.append(error.copy())
            self.model.update(self.pending_features, trend)
        full = self.base.get_action(obs)
        fallback = self.base.last_before_lift_action
        if fallback is None:
            raise ValueError('same-step pre-thermal action missing')
        protected = self.base._in_pi_window(obs) or float(obs[self.base.occupancy_idx]) > 0
        different = any(not np.array_equal(full[k], fallback[k]) for k in full)
        choose_fallback = False
        reason = 'full'
        full_risk = fallback_risk = None
        if protected:
            self.protected_calls += 1
        if self.mode != 'disabled' and protected and different:
            low, high = self.base._comfort_band
            projected = temp + np.clip(2 * trend, -.5, .5)
            if self.mode == 'threshold':
                choose_fallback = bool(np.any((projected < low + .2) | (projected > high - .2)))
                reason = 'threshold' if choose_fallback else reason
            else:
                width = self.radius()
                if self.calls < 288 or width is None:
                    choose_fallback = True
                    self.warmup_vetoes += 1
                    reason = 'insufficient_history'
                else:
                    full_risk = self.risk(temp, trend, obs, full, width)
                    fallback_risk = self.risk(temp, trend, obs, fallback, width)
                    choose_fallback = full_risk > .05 and full_risk > fallback_risk + .02
                    reason = 'forecast_comparison' if choose_fallback else reason
                    self.searches += 1
                    self.candidate_evaluations += 2
        chosen = fallback if choose_fallback else full
        chosen = {k:np.array(v, copy=True) for k,v in chosen.items()}
        self.vetoes += int(choose_fallback)
        self.last_decision = dict(veto=choose_fallback, reason=reason,
                                  full_risk=full_risk, fallback_risk=fallback_risk,
                                  protected=bool(protected), different=bool(different))
        self.pending_features = None if self.previous_action is None else self.features(temp, trend, obs, self.previous_action)
        self.previous_action = {k:np.array(v, copy=True) for k,v in chosen.items()}
        self.previous_temperature = temp.copy()
        self.calls += 1
        self.seconds += time.perf_counter() - started
        return chosen

    def report(self):
        return dict(mode=self.mode, calls=self.calls, vetoes=self.vetoes,
                    protected_calls=self.protected_calls, warmup_vetoes=self.warmup_vetoes,
                    searches=self.searches, candidate_evaluations=self.candidate_evaluations,
                    online_samples=self.model.count, controller_seconds=self.seconds,
                    prequential_zone_checks=self.zone_checks,
                    prequential_coverage=None if not self.zone_checks else self.covered_zone_checks/self.zone_checks,
                    mean_empirical_radius_K=None if not self.zone_checks else self.width_sum/self.zone_checks,
                    scope='Same-step pre-thermal allocation veto; empirical error envelope, not calibrated safety or V10-trajectory equivalence.')

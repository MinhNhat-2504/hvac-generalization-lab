"""Bounded filtered temperature-rate term on V10's zone demand.

No offline fitting, simulator truth, reward or calendar/scenario identifiers.
The PI integral and the inherited plant coordination are retained. This is a
new Kaggle experiment, not part of the frozen paper/controller studies.
"""
import numpy as np
from hvaclab.policies.heating_damper_curve import HeatingDamperCurvePolicy


def corrected_demand(demand,filtered_rate,kp,horizon,limit,heating_only):
    if not np.isfinite(demand) or not np.isfinite(filtered_rate):raise ValueError('nonfinite demand/rate')
    if heating_only and demand>=0:return float(demand)
    correction=float(np.clip(kp*horizon*filtered_rate,-limit,limit))
    # A derivative term moderates or strengthens existing demand; it cannot
    # reverse heating/cooling direction by itself at the band center.
    proposed=float(np.clip(demand+correction,-1.,1.))
    return max(0.,proposed) if demand>0 else min(0.,proposed) if demand<0 else 0.


class TrendDampedPolicy(HeatingDamperCurvePolicy):
    def __init__(self,*args,trend_horizon=0.,trend_limit=.15,trend_alpha=.5,trend_heating_only=False,**kwargs):
        if not 0<=trend_horizon<=2 or not 0<trend_limit<=.15 or not 0<trend_alpha<=1:
            raise ValueError('invalid bounded trend setting')
        self.trend_horizon=float(trend_horizon);self.trend_limit=float(trend_limit)
        self.trend_alpha=float(trend_alpha);self.trend_heating_only=bool(trend_heating_only)
        super().__init__(*args,**kwargs)
        self._trend_previous={};self._trend_rate={};self._trend_correction={};self.trend_changed_zone_steps=0

    def reset(self):
        super().reset();self._trend_previous={};self._trend_rate={};self._trend_correction={};self.trend_changed_zone_steps=0

    def get_action(self,obs):
        self._trend_correction={}
        if self.trend_horizon>0 and self._in_pi_window(obs):
            current={v:float(self._denormalize_zone_temp(obs[i])) for c in self.ahu_controllers for v,i,_ in c['zones']}
            for v,t in current.items():
                old=self._trend_previous.get(v)
                if old is not None and np.isfinite(t) and np.isfinite(old):
                    rate=self.trend_alpha*(t-old)+(1-self.trend_alpha)*self._trend_rate.get(v,0.)
                    self._trend_rate[v]=float(np.clip(rate,-1.,1.));self._trend_correction[v]=self._trend_rate[v]
            self._trend_previous={v:t for v,t in current.items() if np.isfinite(t)}
        else:self._trend_previous.clear();self._trend_rate.clear()
        return super().get_action(obs)

    def _command_zones(self,continuous,zones,obs,low,high):
        super()._command_zones(continuous,zones,obs,low,high)
        if self.trend_horizon==0 or not (self.zone_pi_enabled and self._pi_active):return
        for v,_,indices in zones:
            if v not in self._trend_correction:continue
            original=self._zone_u.get(v,0.)
            demand=corrected_demand(original,self._trend_correction[v],self.zone_kp,self.trend_horizon,self.trend_limit,self.trend_heating_only)
            if demand==original:continue
            self._zone_u[v]=demand;self.trend_changed_zone_steps+=1
            damper=indices.get('supply_air_damper_percentage_command');valve=indices.get('reheat_valve_percentage_command')
            if damper is not None:
                fraction=abs(demand) if demand>=0 else (-demand)**self.heating_damper_exponent
                continuous[damper]=np.float32(2*fraction-1.)
            if valve is not None:continuous[valve]=np.float32(2*max(0.,-demand)**self.reheat_exponent-1.)

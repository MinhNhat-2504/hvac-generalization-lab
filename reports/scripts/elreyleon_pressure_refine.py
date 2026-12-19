"""Pressure-grid refinement only; original M1/R2, SAT/recirculation and costs.

All old operating points remain feasible. Additional pressure levels are the
geometric midpoint of each existing interval, inside the original bounds.
"""
import numpy as np
import elreyleon_guards as guards


def refined_grid(values):
    old=np.asarray(values,dtype=float)
    assert old.ndim==1 and len(old)>1 and np.all(np.isfinite(old))
    assert np.all(old>0) and np.all(np.diff(old)>0)
    return np.sort(np.concatenate((old,np.sqrt(old[:-1]*old[1:]))))


def make(base, notebook_path=None, enabled=True):
    original=np.asarray(base.PRESSURES,dtype=float).copy()
    grid=refined_grid(original) if enabled else original.copy()
    parent=guards.make(base,("M1","R2"))
    class PressureRefined(parent):
        PRESSURES=grid
        def reset(self):
            super().reset()
            self.pressure_refine_stats=dict(levels=len(grid),dispatch_calls=0,new_pressure_hits=0)
        def _dispatch(self,group,*args,**kwargs):
            result=super()._dispatch(group,*args,**kwargs)
            self.pressure_refine_stats["dispatch_calls"]+=1
            if result["run"] and not np.any(np.isclose(result["pressure"],original,rtol=0,atol=1e-6)):
                self.pressure_refine_stats["new_pressure_hits"]+=1
            return result
    PressureRefined.__name__=PressureRefined.__qualname__="Guarded_R2_PressureRefined"
    return PressureRefined

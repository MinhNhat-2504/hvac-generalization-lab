"""Diagnostic load interventions, never a deployable policy or occupancy edit."""
import numpy as np


def hold_loads(simulator,background=False,people=False):
    if background:
        simulator._internal_gain_w_per_m2 *= simulator._internal_gain_standby_fraction
        simulator._internal_gain_standby_fraction = 1.
    if people:
        # Remove sensible heat only. The occupancy object, observations,
        # reward weights, comfort schedule and all commands remain intact.
        simulator._occupant_sensible_heat_w = 0.


def contrasts(paths):
    a,b,c,d=(np.asarray(paths[k],dtype=float) for k in ('control','background_held','people_held','both_held'))
    if not all(x.shape==a.shape and np.isfinite(x).all() for x in (a,b,c,d)):raise ValueError('Invalid paired paths')
    interaction=a-b-c+d
    background=.5*((a-b)+(c-d));people=.5*((a-c)+(b-d))
    if not np.allclose(background+people,a-d,atol=1e-12,rtol=0):raise ValueError('Factorial closure failed')
    return dict(background_with_people=a-b,people_with_background=a-c,interaction=interaction,
        symmetric_background=background,symmetric_people=people,total=a-d)

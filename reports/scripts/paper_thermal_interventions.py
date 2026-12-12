"""Offline matched-geometry thermal/controller-history interventions only."""
import copy
import hashlib
import numpy as np

MEMORY_FIELDS=('_zone_integral','_zone_u','_hold_left','_held_action','_water_integral')


def signature(array):
    x=np.ascontiguousarray(array)
    return hashlib.sha256(str(x.shape).encode()+str(x.dtype).encode()+x.tobytes()).hexdigest()


def snapshot(env,policy):
    sim=env.building.simulator;solver=sim._solver
    return dict(grid=np.array(sim.building.temp,copy=True),mass=np.array(solver._mass_temp,copy=True),
                solved=np.array(solver._solved,copy=True),coupling=np.array(solver._mass_coupling,copy=True),
                epoch=env.current_simulation_timestamp.value/1e9,
                memory={k:copy.deepcopy(getattr(policy,k)) for k in MEMORY_FIELDS})


def transplant(env,policy,donor,grid=False,mass=False,memory=False):
    before=snapshot(env,policy)
    if before['epoch']!=donor['epoch']:raise ValueError('donor clock differs')
    for field in ('grid','mass','solved','coupling'):
        if before[field].shape!=donor[field].shape:raise ValueError('donor shape differs')
        if not np.all(np.isfinite(donor[field])):raise ValueError('nonfinite donor state')
    if not np.array_equal(before['solved'],donor['solved']) or not np.array_equal(before['coupling'],donor['coupling']):
        raise ValueError('thermal discretization differs')
    sim=env.building.simulator
    if grid:sim.building.temp[:]=donor['grid']
    if mass:sim._solver._mass_temp[:]=donor['mass']
    if memory:
        for key in MEMORY_FIELDS:setattr(policy,key,copy.deepcopy(donor['memory'][key]))
    after=snapshot(env,policy)
    for field,swapped in (('grid',grid),('mass',mass)):
        if not np.array_equal(after[field],donor[field] if swapped else before[field]):raise ValueError('incorrect intervention '+field)
    return dict(grid_swapped=grid,mass_swapped=mass,pi_hold_water_memory_swapped=memory,
                grid_max_change_K=float(np.max(np.abs(after['grid']-before['grid']),initial=0)),
                mass_max_change_K=float(np.max(np.abs(after['mass']-before['mass']),initial=0)),
                initial_grid_sha256=signature(after['grid']),initial_mass_sha256=signature(after['mass']),
                scope='Conditional simulator state edit, not a physically realizable reset; recipient HVAC state, observation queue and projection history retained. Future public feedback may mediate downstream differences.')

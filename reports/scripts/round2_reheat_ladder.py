"""Predeclared actuator ladder and public-only checkpoint selection."""
import numpy as np

BRANCHES=('reference','sham','valve_0','valve_005','valve_010','valve_025','valve_050','valve_100')
FRACTIONS=dict(valve_0=0.,valve_005=.05,valve_010=.10,valve_025=.25,valve_050=.50,valve_100=1.)
WINDOWS=(('unoccupied',432,864),('arrival',864,882))


def candidate_window(index,headcount):
    return [label for label,start,stop in WINDOWS if start<=index<stop and ((headcount==0) if label=='unoccupied' else headcount>0)]


def select_region(raw,pump_on,vavs):
    r=np.asarray(raw)
    if r.shape!=(len(vavs),5) or not np.isfinite(r).all():raise ValueError('Invalid public raw inputs')
    eligible=np.flatnonzero((r[:,0]>1e-8)&(r[:,1]>0)&(r[:,3]>r[:,2])) if pump_on else []
    return min(eligible,key=lambda z:int(vavs[z].rsplit('_',1)[1])) if len(eligible) else None


def ladder_action(reference,index,name):
    if name not in BRANCHES:raise ValueError('Unknown ladder arm')
    result={k:np.array(v,copy=True) for k,v in reference.items()}
    if name in FRACTIONS:result['continuous_action'][index]=2*FRACTIONS[name]-1
    before=(float(reference['continuous_action'][index])+1)/2
    actual=(float(result['continuous_action'][index])+1)/2
    return result,float(actual),float(actual-before)

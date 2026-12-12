"""Small signed valve changes, explicitly preserving boundary aliases."""
import numpy as np

REQUESTS={'reference':0.,'sham':0.,'zero':0.,'minus_010':-.01,'minus_025':-.025,'minus_050':-.05,'minus_100':-.10,'plus_010':.01,'plus_025':.025,'plus_050':.05,'plus_100':.10}
BRANCHES=tuple(REQUESTS)

def local_action(reference,index,name):
    if name not in REQUESTS:raise ValueError('Unknown local arm')
    result={k:np.array(v,copy=True) for k,v in reference.items()}
    before=(float(reference['continuous_action'][index])+1)/2
    if REQUESTS[name]:result['continuous_action'][index]=2*np.clip(before+REQUESTS[name],0,1)-1
    actual=(float(result['continuous_action'][index])+1)/2
    return result,actual,actual-before

def aliases(branches):
    """Deduplicate by actual complete command, never by outcome similarity."""
    seen={};result={}
    for branch in branches:
        signature=tuple((k,tuple(np.asarray(branch['action'][k]).ravel())) for k in sorted(branch['action']))
        result[branch['name']]=seen.get(signature)
        seen.setdefault(signature,branch['name'])
    return result

def public_features(state,prefix,branch):
    origin=state['public_origin'];target=state['target'];i=state['index']
    t=origin['received_temperature_K'][target];raw=origin['raw_flow_valve_supply_water_pressure'][target]
    trend1=t-prefix[max(0,i-1)]['received_temperature_K'][target]
    trend6=t-prefix[max(0,i-6)]['received_temperature_K'][target]
    return np.asarray([[t,*raw,origin['headcount'],origin['comfort_mode'],branch['valve_fraction'],5*h,trend1,trend6] for h in range(1,7)])

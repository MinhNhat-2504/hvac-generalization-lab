"""Real metadata/controller preflight only: does NOT step the simulator."""
import os,sys
import numpy as np
import energy_campaign_worker as b
from round2_state_machine_v3 import make_policy
def main():
    sys.path.insert(0,str(b.ROOT));os.chdir(b.ROOT)
    from smart_buildings import evaluate as ev
    folder=b.ROOT/'smart_buildings/training_scenarios/building_train_1/atlanta_2'
    env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();obs,_=env.reset()
    parent=b.load('preflight_v12',b.ROOT/'policies/V12.py').FinalPolicy;p=make_policy(parent)(meta,spec)
    tested=[]
    for band in (p.core._comfort_band,(p.core._comfort_band[0],p.core._comfort_band[0]+1),(p.core._comfort_band[0]-2,p.core._comfort_band[1]+2)):
        for temp in (288.,302.):
            goal=p.goal_core(band);x=obs.copy()
            for c in goal.ahu_controllers:
                for _,i,_ in c['zones']:x[i]=(temp-goal.zone_air_temperature_sensor_mean)/goal.zone_air_temperature_sensor_std
            a=p.heating_preference(goal.get_action(x),goal,x);z=ev.validate_action(a,spec)
            assert all(np.isfinite(v).all() and np.array_equal(v,z[k]) for k,v in a.items())
            tested.append(dict(band=band,temperature=temp))
    b.write(b.REPO/'experiments/round2/state_machine_v3_20261205/goal_core_preflight.json',dict(status='pass',cases=tested,scope='Actual metadata/action specs; synthetic public temperatures; env.reset only, no simulation step or rollout performance claim.'))
    print('SIX_REAL_GOAL_CORE_PREFLIGHTS_PASS')
if __name__=='__main__':main()

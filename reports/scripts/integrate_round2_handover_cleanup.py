"""Short real-simulation integration: carried core handed over, cleanup fires, actions valid."""
import os,sys,random,argparse
import numpy as np
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/handover_cleanup_20261206'
def main(arm):
 sys.path.insert(0,str(b.ROOT));os.chdir(b.ROOT)
 from numba import njit
 from smart_buildings import evaluate as ev
 @njit
 def seed(n):np.random.seed(n)
 random.seed(20261202);np.random.seed(20261202);seed(20261202)
 folder=b.ROOT/'smart_buildings/training_scenarios/building_train_1/atlanta_2';env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();m=b.read(OUT/'plan.json')['models'][arm];assert b.sha(b.REPO/m['path'])==m['sha256']
 model=b.load('integration_model',b.REPO/m['path']);base=b.load('integration_base',b.ROOT/'policies/V12.py');p=model.make_policy(base.FinalPolicy)(meta,spec);obs,_=env.reset()
 for i in range(1152):
  a=p.get_action(obs);z=ev.validate_action(a,spec);assert all(np.isfinite(v).all() and np.array_equal(v,z[k]) for k,v in a.items())
  obs,reward,done,trunc,_=env.step(a);assert np.isfinite(reward) and not(done or trunc)
  if p.cleanups and i>=p.cleanups[0]+48:break
 assert p.cleanups,'cleanup never fired within 1152 steps'
 b.write(OUT/'integration'/(arm+'.json'),dict(status='pass',arm=arm,steps=i+1,cleanups=p.cleanups,model_sha256=b.sha(b.REPO/m['path']),scope='Actual simulation/action validation; not performance.'))
 print('ACTUAL_INTEGRATION_PASS',arm,p.cleanups,flush=True)
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True);main(ap.parse_args().arm)

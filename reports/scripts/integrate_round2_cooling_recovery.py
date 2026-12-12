"""Actual short environment integration: require cooling recovery and carried occupied core."""
import os,sys,random,argparse
import numpy as np
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/cooling_recovery_backup_20261205'
def main(arm):
 sys.path.insert(0,str(b.ROOT));os.chdir(b.ROOT)
 from numba import njit
 from smart_buildings import evaluate as ev
 @njit
 def seed(n):np.random.seed(n)
 random.seed(20261202);np.random.seed(20261202);seed(20261202)
 folder=b.ROOT/'smart_buildings/training_scenarios/building_train_8/phoenix_4';env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();m=b.read(OUT/'plan.json')['models'][arm];assert b.sha(b.REPO/m['path'])==m['sha256']
 model=b.load('integration_model',b.REPO/m['path']);base=b.load('integration_base',b.ROOT/'policies/V12.py');p=model.make_policy(base.FinalPolicy)(meta,spec);obs,_=env.reset();cool=False;carried=False;tail=0
 for i in range(1152):
  previous=p.mode;core=p.recovery;a=p.get_action(obs);z=ev.validate_action(a,spec);assert all(np.isfinite(v).all() and np.array_equal(v,z[k]) for k,v in a.items())
  cool |= p.mode=='RECOVERY' and p.cooling_recovery
  if cool and previous=='RECOVERY' and p.mode=='OCCUPIED':
   assert p.core is core and p.core._comfort_band==p.nominal_band;carried=True
  if carried:tail+=1
  obs,reward,done,trunc,_=env.step(a);assert np.isfinite(reward) and not(done or trunc)
  if (i+1)%144==0:print('INTEGRATION',arm,i+1,'cooling',cool,'carry',carried,flush=True)
  if carried and tail>=48:break
 assert cool and carried and tail>=48,'No actual cooling recovery+occupied handoff within fixed1152step budget; stop, do not silently pass'
 b.write(OUT/'integration'/(arm+'.json'),dict(status='pass',arm=arm,steps=i+1,cooling_exercised=cool,occupied_core_carried=carried,post_handoff_steps=tail,model_sha256=b.sha(b.REPO/m['path']),scope='Actual simulation/action validation, bounded1152steps. Not full episode performance.'))
 print('ACTUAL_INTEGRATION_PASS',arm,flush=True)
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True);main(ap.parse_args().arm)

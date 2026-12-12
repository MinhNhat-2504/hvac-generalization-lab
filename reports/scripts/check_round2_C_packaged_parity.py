"""Real metadata/action spec, synthetic public observation parity. No simulator steps."""
import os,sys
import numpy as np
import energy_campaign_worker as b
ROOT=b.REPO/'experiments/round2/morning_abc_20261205';OUT=ROOT/'delivery_C'
def main():
 sys.path.insert(0,str(b.ROOT));os.chdir(b.ROOT)
 from smart_buildings import evaluate as ev
 folder=b.ROOT/'smart_buildings/training_scenarios/building_train_1/atlanta_2';env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();obs,_=env.reset()
 base=b.load('parityV12',b.ROOT/'policies/V12.py');plan=b.read(ROOT/'plan.json');m=b.load('parityC',b.REPO/plan['models']['C']['path']);p=m.make_policy(base.FinalPolicy)(meta,spec)
 packed=b.load('packedC',OUT/'standalone_policy.py');q=packed.CandidatePolicy(meta,spec)
 modes=set();frames=0;carry=False
 # fractional angles avoid cyclic rounding into previous hour/day.
 for hour,day,occupied,temp,n in [(1,0,False,295.,8),(7,0,False,289.,8),(9,0,True,295.,8),(1,5,False,295.,8)]:
  if day==0 and hour==7:hour=int(p.core.morning_start_hour)-1
  if occupied:hour=int(p.core.morning_start_hour)
  previous=p.recovery
  for _ in range(n):
   x=obs.copy();c=p.core
   for period,value,sinidx,cosidx in [(24,hour,c.hod_sin_index,c.hod_cos_index),(7,day,c.dow_sin_index,c.dow_cos_index)]:
    angle=2*np.pi*(value+.1)/period;x[sinidx]=np.sin(angle);x[cosidx]=np.cos(angle)
   x[p.comfort_now_idx]=int(occupied);x[p.occupancy_idx]=int(occupied)
   for ahu in c.ahu_controllers:
    for _,i,_ in ahu['zones']:x[i]=(temp-c.zone_air_temperature_sensor_mean)/c.zone_air_temperature_sensor_std
   a=p.get_action(x.copy());z=q.get_action(x.copy());assert p.mode==q.mode
   assert all(np.array_equal(a[k],z[k]) for k in a)
   validated=ev.validate_action(z,spec);assert all(np.isfinite(z[k]).all() and np.array_equal(z[k],validated[k]) for k in z)
   modes.add(p.mode);frames+=1
  if occupied:carry=p.core is previous;assert carry
 assert modes=={'OFF','WEEKEND','RECOVERY','OCCUPIED'}
 p.reset();q.reset();assert p.mode is None and q.mode is None
 b.write(OUT/'synthetic_parity.json',dict(status='exact_action_parity',frames=frames,modes=sorted(modes),recovery_state_carried=True,reset_checked=True,standalone_sha256=b.sha(OUT/'standalone_policy.py'),model_sha256=b.sha(b.REPO/plan['models']['C']['path']),scope='Real metadata/action spec, synthetic public temperatures/time; env.reset only. NOT actual observation replay or full runtime/score qualification.'))
 print('C_PACKAGED_PARITY_PASS_32_FRAMES_FOUR_MODES_NO_ROLLOUT')
if __name__=='__main__':main()

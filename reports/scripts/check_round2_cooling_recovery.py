import os,sys
import numpy as np
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/cooling_recovery_backup_20261205'
def main():
 sys.path.insert(0,str(b.ROOT));os.chdir(b.ROOT)
 from smart_buildings import evaluate as ev
 folder=b.ROOT/'smart_buildings/training_scenarios/building_train_8/phoenix_4';env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec();obs,_=env.reset();base=b.load('coolbackupV12',b.ROOT/'policies/V12.py');tested=[]
 for name,m in b.read(OUT/'plan.json')['models'].items():
  assert b.sha(b.REPO/m['path'])==m['sha256'];model=b.load('coolbackup'+name,b.REPO/m['path'])
  for temperature in (289.,302.):
   p=model.make_policy(base.FinalPolicy)(meta,spec)
   for offset,occupied in [(-4,False),(-1,False),(0,True)]:
    x=obs.copy();c=p.core;hour=(int(c.morning_start_hour)+offset)%24
    for period,value,sini,cosi in [(24,hour,c.hod_sin_index,c.hod_cos_index),(7,0,c.dow_sin_index,c.dow_cos_index)]:
     angle=2*np.pi*(value+.1)/period;x[sini]=np.sin(angle);x[cosi]=np.cos(angle)
    x[p.comfort_now_idx]=int(occupied);x[p.occupancy_idx]=int(occupied)
    for ahu in c.ahu_controllers:
     for _,i,_ in ahu['zones']:x[i]=(temperature-c.zone_air_temperature_sensor_mean)/c.zone_air_temperature_sensor_std
    a=p.get_action(x);valid=ev.validate_action(a,spec);assert all(np.isfinite(v).all() and np.array_equal(v,valid[k]) for k,v in a.items())
    tested.append(dict(variant=name,temp=temperature,occupied=occupied,mode=p.mode))
 b.write(OUT/'preflight.json',dict(status='pass',cases=tested,checks=len(tested),scope='Actualmetadata/spec, syntheticpublicsensorhistory, env.reset only/noenv.step; NOTrolloutgain'))
 print('COOLING_RECOVERY_REAL_SPEC_PASS',len(tested))
if __name__=='__main__':main()

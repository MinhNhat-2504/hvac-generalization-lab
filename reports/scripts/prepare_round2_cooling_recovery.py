"""Prepare cooling-only recovery fallback experiment; no rollout launch."""
from pathlib import Path
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/cooling_recovery_backup_20261205'
def main():
 assert not (OUT/'plan.json').exists(),'Version the plan instead of overwriting'
 abc=b.read(b.REPO/'experiments/round2/morning_abc_20261205/plan.json');p=b.REPO/abc['models']['C']['path'];assert b.sha(p)==abc['models']['C']['sha256'];base=p.read_text();models={}
 for name,lead,depth in [('lead_only',12,0.),('target_only',0,.5),('joint',12,.5)]:
  s=base.replace('import numpy as np',f'import numpy as np\nCOOLING_EXTRA_LEAD={lead}\nCOOLING_TARGET_DEPTH={depth!r}')
  s=s.replace('self.lead_updates=[]','self.lead_updates=[];self.cooling_recovery=False;self.nominal_band=tuple(self.core._comfort_band);self.recovery_diagnostics=[]')
  s=s.replace('        def heating_preference(self,action,p,obs):', '''        def cooling_dominant(self,obs):
            lo,hi=self.nominal_band;ts=np.array([self.core._denormalize_zone_temp(obs[i]) for c in self.core.ahu_controllers for _,i,_ in c['zones']])
            cold=np.maximum(lo-ts,0.);hot=np.maximum(ts-(hi-.25),0.)
            return bool(float(hot.mean())>.1 and float(hot.mean())>2*float(cold.mean()) and float(np.mean(ts<lo+.25))<=.1)
        def restore_nominal_goal(self):
            self.recovery._comfort_band=self.nominal_band
            self.recovery.comfort_temp_window=self.original_comfort_window
            self.recovery.eco_temp_window=self.original_eco_window
        def heating_preference(self,action,p,obs):''')
  s=s.replace("            mode='OCCUPIED'", "            cooling=self.cooling_recovery if self.mode=='RECOVERY' else self.cooling_dominant(obs)\n            effective_lead=min(72,self.lead_steps+(COOLING_EXTRA_LEAD if cooling else 0))\n            mode='OCCUPIED'")
  s=s.replace('c._steps_until_window(h,d)<=self.lead_steps','c._steps_until_window(h,d)<=effective_lead')
  s=s.replace("                if mode=='RECOVERY':self.recovery=self.goal_core((lo,hi));self.ready_step=None", """                if mode=='RECOVERY':
                    self.cooling_recovery=cooling
                    self.recovery=self.goal_core((lo,hi));self.original_comfort_window=tuple(getattr(c,'comfort_temp_window',self.nominal_band));self.original_eco_window=tuple(getattr(c,'eco_temp_window',self.nominal_band))
                    depth=min(COOLING_TARGET_DEPTH,.25*(hi-lo)) if cooling else 0.
                    self.recovery._comfort_band=(lo,hi-depth);self.recovery.comfort_temp_window=(lo,hi-depth);self.recovery.eco_temp_window=(lo,hi-depth)
                    self.ready_step=None;self.recovery_diagnostics.append(dict(step=self.step,cooling=bool(cooling),effective_lead=effective_lead,target_band=list(self.recovery._comfort_band)))""")
  s=s.replace("                    self.core=self.recovery if previous=='RECOVERY'", "                    if previous=='RECOVERY':self.restore_nominal_goal()\n                    self.cooling_recovery=False\n                    self.core=self.recovery if previous=='RECOVERY'")
  dest=OUT/'models'/(name+'.py');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(s);compile(s,str(dest),'exec');models[name]=dict(path=dest.relative_to(b.REPO).as_posix(),sha256=b.sha(dest))
 b.write(OUT/'plan.json',dict(status='prepared_conditional_not_started',reference='Frozen C, no changes to original ABC campaign',base_C_sha256=b.sha(p),models=models,cases=abc['cases'],primary='joint',diagnostic_arms=['lead_only','target_only'],eligibility='Only after trigger_screen/result.json exists, complete_development_screen and gate_qualified==0; otherwise retain as backup, no automatic launch',cooling_detector='Received public room T: mean hot gap above(upper-.25K)>.1K, >2xmean cold gap belowlower, fraction T<lower+.25K <=.1. Freeze decision on recovery entry. No climateIDs.',intervention='Lead+12steps (1h), effective cap72 only cooling; target upper-.5K (capped onequarter bandwidth), keeps loweredge. PIcentre shifts by HALF upperedge reduction; not a .5K SAT drop. Restore full nominalgoal and original comfort/eco windows at occupied transition, carry PI/hold; target change can disturb integral, measure it.',criteria='Joint primary:meanloss>=1%betterV12, eachcase<=5%regression; compare frozenC secondary with morning metrics. Allarmsover10cases; no posthocpromotion of diagnosticarm.',required_before_run=['Unit continuity/reset/detector tests','Actual metadata action-spec tests','Three integration rollouts; all30newfull episodes only after those pass','New evidence after selection before claiming generalization'],weekend_only='Separate ablation only; not a promoted candidate',uploads=0,tuning_started=False))
 print('COOLING_RECOVERY_BACKUP_PREPARED_NOT_STARTED')
if __name__=='__main__':main()

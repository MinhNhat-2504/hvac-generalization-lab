"""Read actual valve settings at solver entry; replicate only Denver traces."""
import copy
import json
import os
import shutil
import sys
import numpy as np
import run_round2_reheat_response as original
from run_round2_room_dynamics import REPO,ROOT,CASES,sha,write

OUT=REPO/'experiments/round2/analysis/reheat_response/delivery_audit'


def main():
    OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    beforeload=ev.load_hybrid_environment;parent=original.OUT;records=[];patched=[]
    protocol=dict(source_sha256=sha(__file__),parent_protocol_sha256=sha(parent/'protocol.json'),indices=[1,3],
        parent_inputs={str(i):sha(parent/('__'.join(CASES[i])+'.json')) for i in (1,3)},
        scope='Additional read-only actuator-delivery replication of the same Denver valve branches. Actual command/setting/flow at solver entry only; every parent result must remain identical. No new parameter selection/controller/gate.')
    file=OUT/'audit_protocol.json'
    if file.exists() and json.loads(file.read_text())!=protocol:raise ValueError('Delivery audit protocol differs')
    if not file.exists():write(file,protocol)
    shutil.copyfile(parent/'protocol.json',OUT/'protocol.json')
    def load(*a,**k):
        env=beforeload(*a,**k);cls=type(env.building.simulator)
        if not patched:
            native=cls.finite_differences_timestep
            def solve(self,*args,**kwargs):
                # Parent installs its non-mutating telemetry hook around this
                # function; its closure marks only branch steps as active.
                marker=sys._getframe(1).f_locals.get('telemetry',{})
                if marker.get('active') and kwargs.get('air_side_conductance') is not None:
                    records.append({v:dict(command=float(obj.reheat_valve_command),setting=float(obj.reheat_valve_setting),flow=float(obj.flow_rate_demand)) for v,obj in self.hvac.vavs.items()})
                return native(self,*args,**kwargs)
            cls.finite_differences_timestep=solve;patched.append((cls,native))
        return env
    reports=[]
    for i in (1,3):
        records.clear();ev.load_hybrid_environment=load;original.OUT=OUT
        try:original.worker(i)
        finally:
            ev.load_hybrid_environment=beforeload;original.OUT=parent
            for cls,native in patched:cls.finite_differences_timestep=native
            patched.clear()
        key='__'.join(CASES[i]);before=json.loads((parent/(key+'.json')).read_text());after=json.loads((OUT/(key+'.json')).read_text())
        if before!=after:raise ValueError('Readback instrumentation changed parent result')
        expected=sum(len(s['branches'])*6 for s in before['states'])
        if len(records)!=expected:raise ValueError('Readback step count differs')
        cursor=0;branches=[]
        for s in before['states']:
            v=s['vav'];valve=s['valve_index']
            for branch in s['branches']:
                fraction=(branch['action']['continuous_action'][valve]+1)/2;trace=copy.deepcopy(records[cursor:cursor+6]);cursor+=6
                for record,oldtrace in zip(trace,branch['telemetry']):
                    if abs(record[v]['command']-fraction)>1e-7 or abs(record[v]['setting']-fraction)>1e-7:raise ValueError('Physical target valve did not accept command')
                    if abs(record[v]['flow']-oldtrace[v]['flow_m3s'])>1e-12:raise ValueError('Readback flow differs')
                branches.append(dict(index=s['index'],vav=v,name=branch['name'],requested_fraction=fraction,trace=trace))
        reports.append(dict(case=key,all_parent_results_exact=True,branches=branches,parent_sha256=sha(parent/(key+'.json'))))
        print('REHEAT_DELIVERY_VERIFIED',key,flush=True)
    write(OUT/'verified_review.json',dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(file),cases=reports,
        scope=protocol['scope']))


if __name__=='__main__':main()

"""Exact reproduction check where old and expanded valve studies overlap."""
import json
import numpy as np
from run_round2_reheat_cohort import OUT,REPO,sha,write


def main():
    parent=REPO/'experiments/round2/analysis/reheat_response'
    review=json.loads((OUT/'verified_review.json').read_text())
    if review['status']!='complete_verified':raise ValueError('Full expanded collection not verified')
    records=[];inputs={}
    for case in review['cases']:
        old_path=parent/(case['case']+'.json');new_path=OUT/(case['case']+'.json')
        if not old_path.exists():continue
        old=json.loads(old_path.read_text());new=json.loads(new_path.read_text())
        inputs[old_path.relative_to(REPO).as_posix()]=sha(old_path);inputs[new_path.relative_to(REPO).as_posix()]=sha(new_path)
        for state in new['states']:
            matched=[s for s in old.get('states',[]) if s['index']==state['index'] and s['vav']==state['vav']]
            if not matched:continue
            for new_name,old_name in (('reference','reference'),('sham','sham'),('valve_0','closed')):
                a=next(b for b in state['branches'] if b['name']==new_name);b=next(b for b in matched[0]['branches'] if b['name']==old_name)
                for field in a['action']:np.testing.assert_array_equal(a['action'][field],b['action'][field])
                np.testing.assert_array_equal(a['private_physical_temperature_K'][:6],b['actual'])
                np.testing.assert_array_equal(a['rows'][:6],b['rows'])
                for t,rt in zip(a['private_telemetry'][:6],b['telemetry']):
                    if t.keys()!=rt.keys():raise ValueError('Replicated telemetry coverage differs')
                    for v in t:
                        for name in ('heat_W','entering_water_K','supply_K','flow_m3s','sat_K'):
                            if t[v][name]!=rt[v][name]:raise ValueError('Replicated solver telemetry differs')
            records.append(dict(case=case['case'],index=state['index'],vav=state['vav'],branches=['reference','sham','closed'],physical_steps_exact=6))
    write(OUT/'replication_review.json',dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),inputs=inputs,matched_states=records,
        scope='Integrity reproduction of overlapping old exposed checkpoints only; not extra independent data or a performance test. Nonoverlapping states remain new intervention measurements on exposed training scenarios.'))
    print('OLD_REHEAT_OVERLAP_EXACT',len(records),'shared checkpoints')


if __name__=='__main__':main()

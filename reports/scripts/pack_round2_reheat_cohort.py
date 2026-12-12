"""Pack public-only supervised rows and separately flagged private diagnostics."""
import json
import shutil
import numpy as np
from run_round2_reheat_cohort import OUT,ROOT,REPO,sha,write,verify_plan

FEATURES=('received_temperature_K','public_airflow_proxy_m3s','reference_valve_fraction','public_supply_proxy_K','public_water_K','command_pressure_bar','public_headcount','public_comfort_mode','candidate_valve_fraction','horizon_minutes','received_temperature_change_5min_K','received_temperature_change_30min_K')


def table_for_state(state,prefix):
    index=state['index'];target=state['target'];origin=state['public_origin'];raw=origin['raw_flow_valve_supply_water_pressure'][target]
    t=origin['received_temperature_K'][target]
    delta1=t-prefix[max(0,index-1)]['received_temperature_K'][target]
    delta6=t-prefix[max(0,index-6)]['received_temperature_K'][target]
    ref=state['branches'][0];values=[];public=[];private=[];roles=[]
    for branch in state['branches']:
        for h in range(6):
            values.append([t,*raw,origin['headcount'],origin['comfort_mode'],branch['valve_fraction'],5*(h+1),delta1,delta6])
            # The second through seventh returned observations reveal the
            # first through sixth post-action physical intervals (audit separately).
            public.append(branch['public_received_temperature_K'][h+1][target]-ref['public_received_temperature_K'][h+1][target])
            private.append(branch['private_physical_temperature_K'][h][target]-ref['private_physical_temperature_K'][h][target])
            roles.append(branch['name'])
    result=dict(public_features=np.asarray(values),public_delayed_effect_label_K=np.asarray(public),private_diagnostic_physical_effect_K=np.asarray(private),branch_name=np.asarray(roles),
        intervention_row=np.asarray([name not in ('reference','sham') for name in roles]))
    if result['public_features'].shape!=(48,len(FEATURES)) or not all(np.isfinite(result[k]).all() for k in ('public_features','public_delayed_effect_label_K','private_diagnostic_physical_effect_K')):raise ValueError('Invalid public learning table')
    return result


def main():
    plan=verify_plan();review_path=OUT/'verified_review.json';review=json.loads(review_path.read_text())
    if review['status']!='complete_verified' or review['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Full audit required')
    target=OUT/'dataset';public_dir=target/'public';private_dir=target/'private_diagnostics'
    public_dir.mkdir(parents=True,exist_ok=True);private_dir.mkdir(exist_ok=True);artifacts={};case_rows=[]
    for case in plan['cases']:
        key=case['building']+'__'+case['weather'];path=OUT/(key+'.json')
        if sha(path)!=review['inputs'][key]:raise ValueError('Case changed since audit')
        data=json.loads(path.read_text());parts=[];windows=[];origins=[];vavs=[]
        for state in data['states']:
            parts.append(table_for_state(state,data['public_prefix']));windows.extend([state['window']]*48);origins.extend([state['index']]*48);vavs.extend([state['vav']]*48)
        packed={name:np.concatenate([r[name] for r in parts]) if parts else np.empty((0,len(FEATURES))) if name=='public_features' else np.empty(0,dtype='U16') if name=='branch_name' else np.empty(0,dtype=bool) if name=='intervention_row' else np.empty(0) for name in ('public_features','public_delayed_effect_label_K','private_diagnostic_physical_effect_K','branch_name','intervention_row')}
        packed.update(window=np.asarray(windows,dtype='U16'),origin=np.asarray(origins,dtype=int),vav=np.asarray(vavs,dtype='U32'))
        public={name:value for name,value in packed.items() if not name.startswith('private_')}
        public['label_available_after_minutes']=public['public_features'][:,9]+5
        p=public_dir/(key+'.npz');np.savez_compressed(p,**public);artifacts[p.relative_to(target).as_posix()]=sha(p)
        private=dict(private_diagnostic_physical_effect_K=packed['private_diagnostic_physical_effect_K'],origin=packed['origin'],vav=packed['vav'],window=packed['window'])
        p=private_dir/(key+'.npz');np.savez_compressed(p,**private);artifacts[p.relative_to(target).as_posix()]=sha(p)
        metadata=dict(data['public_metadata']);metadata['spatial_metadata']={}
        for filename in ('floor_plan.npy','zone_map.npy'):
            source=ROOT/'smart_buildings/training_scenarios'/case['building']/case['weather']/filename
            if not source.exists():continue
            digest=sha(source);geometry=public_dir/'geometry'/(digest+'_'+filename);geometry.parent.mkdir(exist_ok=True)
            if geometry.exists():
                if sha(geometry)!=digest:raise ValueError('Public geometry copy differs')
            else:shutil.copyfile(source,geometry)
            artifacts[geometry.relative_to(target).as_posix()]=digest
            metadata['spatial_metadata'][filename]=dict(file=geometry.relative_to(public_dir).as_posix(),sha256=digest,source='Public participant-facing competition geometry, not solver state')
        p=public_dir/(key+'.metadata.json');write(p,metadata);artifacts[p.relative_to(target).as_posix()]=sha(p)
        case_rows.append(dict(case=key,rows=len(origins),intervention_rows=int(packed['intervention_row'].sum()),states=len(parts)))
    summary=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(review_path),features=FEATURES,artifacts=artifacts,cases=case_rows,
        rows=sum(c['rows'] for c in case_rows),intervention_rows=sum(c['intervention_rows'] for c in case_rows),
        label_timing='publiceffect after returned observation2..7 corresponds to declared5..30min horizons; label_available_after_minutes explicitly10..35. Privatephysicalalignment quantified in parentreview, not silently substituted as publiclabel.',
        restrictions='All18cases are exposed training. Rows share checkpoints/buildings and are not independent. Reference/sham retained for audit; intervention_row marks only six predeclared dose arms, NOT a private/outcome quality filter. Public_features contains no solver telemetry/private wall/mass/coil/Kv/cap/reward or future observations. Private targets physically separated under private_diagnostics/, never training inputs. Public cases only under public/. No fitting/tuning/newcontroller/notebook in this batch.')
    write(target/'schema_and_hashes.json',summary)
    print('PUBLIC_REHEAT_DATASET_VERIFIED',summary['rows'],'rows',summary['intervention_rows'],'intervention rows')


if __name__=='__main__':main()

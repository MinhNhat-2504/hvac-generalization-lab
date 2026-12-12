"""Reset-only participant-visible metadata snapshots; no simulation steps."""
import gc
import json
import os
from pathlib import Path
import sys
import numpy as np
from run_round2_deployment_gate import ROOT,REPO,OUT as DEPLOY,SCENARIOS,read,sha,write,load_module,verify

OUT=DEPLOY.parent/'public_geometry_audit_20261204'

def prepare():
    verify();OUT.mkdir(parents=True,exist_ok=True)
    original=read(DEPLOY.parent/'local_valve_response/protocol.json')['cases'];fresh=read(DEPLOY/'cohort.json')['cases'];cases=[]
    for source,items in (('original',original),('examined_new',fresh)):
        for item in items:
            folder=ROOT/('smart_buildings/training_scenarios' if source=='original' else SCENARIOS)/item['building']/item['weather']
            trace=(DEPLOY.parent/'local_valve_response' if source=='original' else DEPLOY)/(item['building']+'__'+item['weather']+'.json')
            cases.append(dict(building=item['building'],weather=item['weather'],source=source,folder=folder.relative_to(ROOT).as_posix(),public_files={n:sha(folder/n) for n in ('floor_plan.npy','zone_map.npy')},config_sha256=sha(folder/'config.gin'),trace=trace.relative_to(REPO).as_posix(),trace_sha256=sha(trace)))
    paths=('round2_public_geometry.py','test_round2_public_geometry.py','collect_round2_public_metadata.py','analyze_round2_public_geometry.py','audit_round2_public_geometry.py')
    code=('smart_buildings/evaluate.py','smart_buildings/smart_control/simulator/building_utils.py','smart_buildings/smart_control/utils/floor_generator.py','smart_buildings/smart_control/utils/scenario_generator.py','smart_buildings/smart_control/utils/observation_normalizer.py','smart_buildings/smart_control/simulator/vav.py')
    p=dict(status='post_test_public_metadata_diagnosis',cases=cases,sources={n:sha(REPO/'reports/scripts'/n) for n in paths},official_sources={n:sha(ROOT/n) for n in code},shape_review_sha256=sha(DEPLOY.parent/'reheat_shape_development_20261204/verified_review.json'),shape_predictions_sha256=sha(DEPLOY.parent/'reheat_shape_development_20261204/predictions.npz'),model_sha256=sha(DEPLOY.parent/'reheat_shape_development_20261204/fold_models.json'),
        scope='Post-test public-input availability and descriptive gain diagnosis on all307doses/46checkpoints/27cases/9buildings. Reset-only public observations, zero environment steps, no state/thermal/material/coil/private-flow reads. No model fitting, rescaling of forecasts, threshold change, parameter search, new performance confirmation or controller.',
        mapping='Public zone-map 0interior/1wall/2exterior,4connectivity, room_n->VAV_n and publicAHUassignments. Same installed OpenCV algorithm as simulator; verify independently against pure building_utils on participant maps and SciPy component partitions. Exportedmapsalreadyincludeallfloors; never multiply byfloorcount. Cellcountprimary; public generator20cm grid and3mheight only for area/volumeproxies, not effectivecapacitance.',
        airflow='Read each VAV_supply_air_flowrate_setpoint from public RESET observation, exact-match normalization or identity(default0mean/1variance). Nominal design-flow observable, not actual delivered roomflow. Compare acrossweathers, do not assume dynamic prefix flow measured. Existing Nx12 q is command/pressure/AHUcapacity proxy; joining roomarea/qmax cannot retroactively measure actual roomflow.',
        diagnostics='All46checkpoint rows, all307doses retained. For14active checkpoints, aggregate active-dose signed response/drive by checkpoint: median absolute effective gain at5/10/30min, drive=q_est*max(water-SAT,0)/50*(candidate-reference). Primary descriptiveSpearman of30min gain versus1/area; secondary5/10 andq_est/area/perimeter-area, reportall. Report original/examined_new subsets andbuilding-aggregated sensitivity; no pvalues/CIs from correlated doses/states. Show B0401/B0404 contrasts without dropping otherstates. No forecastgain claim or causalidentification from association.')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p
    else:write(path,p)
    return p

def check():
    p=read(OUT/'protocol.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in p['official_sources'].items():assert sha(ROOT/n)==h
    for item in p['cases']:
        for n,h in item['public_files'].items():assert sha(ROOT/item['folder']/n)==h
        assert sha(ROOT/item['folder']/'config.gin')==item['config_sha256']
        assert sha(REPO/item['trace'])==item['trace_sha256']
    base=DEPLOY.parent/'reheat_shape_development_20261204'
    for n,key in (('verified_review.json','shape_review_sha256'),('predictions.npz','shape_predictions_sha256'),('fold_models.json','model_sha256')):assert sha(base/n)==p[key]
    return p

def collect():
    import cv2
    from round2_public_geometry import geometry,native_observation
    p=check();os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import building_utils
    load_module('public_metadata_frozen_manifest',ROOT/'run_round2_baselines.py').check(ROOT)
    for i,item in enumerate(p['cases']):
        key=item['building']+'__'+item['weather'];path=OUT/(key+'.json')
        if path.exists():assert read(path)['protocol_sha256']==sha(OUT/'protocol.json');continue
        write(OUT/'status.json',dict(status='running',completed=i,total=len(p['cases']),case=key))
        folder=ROOT/item['folder'];env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);obs,_=env.reset()
        f=meta['floor_plan'];z=meta['zone_map']
        for n,a in (('floor_plan.npy',f),('zone_map.npy',z)):np.testing.assert_array_equal(a,np.load(folder/n,allow_pickle=False))
        labels,rooms=geometry(f,z,meta['ahu_zone_assignments']);pure,*_=building_utils.construct_building_data_types(floor_plan=f,zone_map=z)
        names=list(meta['observation_field_names']);norm=meta['observation_normalization_metadata']
        for v,d in rooms.items():
            coordinates=np.asarray(pure[d['room']],int);mask=labels==int(v.split('_')[1]);assert len(coordinates)==d['cells']
            np.testing.assert_array_equal(np.column_stack(np.nonzero(mask)),coordinates)
            field=v+'_supply_air_flowrate_setpoint';assert field in names
            value=float(obs[names.index(field)]);nominal=native_observation(value,field,norm);assert np.isfinite(nominal) and nominal>0
            d.update(nominal_flow_m3s=nominal,observed_normalized_flow=value,flow_field=field,flow_normalization=norm.get(field,dict(sample_mean=0.,sample_variance=1.)))
        np.savez_compressed(OUT/(key+'.labels.npz'),labels=labels)
        write(path,dict(status='complete_public_reset_only',protocol_sha256=sha(OUT/'protocol.json'),case=item,opencv_version=cv2.__version__,num_floors=meta['num_floors'],grid_shape=list(z.shape),rooms=rooms,assignments=meta['ahu_zone_assignments'],public_map_hashes=item['public_files'],labels_sha256=sha(OUT/(key+'.labels.npz')),simulation_steps=0,pure_public_mapping_exact=True))
        del env,meta,f,z,labels,pure;gc.collect();print('PUBLIC_METADATA_CASE_COMPLETE',i+1,'/',len(p['cases']),key,flush=True)
    write(OUT/'status.json',dict(status='complete_verified',completed=len(p['cases']),total=len(p['cases']),simulation_steps=0))

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('prepare','collect'):raise ValueError('Use prepare or collect')
    prepare() if sys.argv[1]=='prepare' else collect()

"""Post-hoc Denver_6 event/region audit; never fits or selects a controller."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_round2_room_dynamics import REPO,ROOT,sha,write
from run_round2_horizon_residual import OUT as INPUT
from review_round2_horizon_residual import validate_learning

CASE='building_train_8__denver_6'
OUT=REPO/'experiments/round2/analysis/horizon_event_diagnostic'


def metric(x):
    x=np.asarray(x,dtype=float)
    if not x.size or not np.isfinite(x).all():raise ValueError('Invalid diagnostic values')
    return dict(mae_K=float(abs(x).mean()),bias_K=float(x.mean()),
                p90_absolute_K=float(np.quantile(abs(x),.9)),max_absolute_K=float(abs(x).max()))


def delayed_errors(labels,shape):
    """Reconstruct the estimate available at each origin, not at label arrival."""
    rows=[]
    for label in labels:
        origin=label['origin'];h=label['horizon'];tag=(label['direction'],label['age'],h-1)
        if label['label_index']!=origin+h:raise ValueError('Incorrect horizon label clock')
        w=np.zeros(shape[-1]);cov=np.full(shape[-1],10.);count=0;past=[]
        for previous in labels:
            if previous['label_index']>origin:continue
            if (previous['direction'],previous['age'],previous['horizon']-1)!=tag:continue
            k=cov/(.999+cov);y=np.asarray(previous['residual'])
            w+=k*(y-w);cov=(cov-k*cov)/.999;count+=1;past.append(previous['origin'])
        y=np.asarray(label['residual'])
        if y.shape!=w.shape:raise ValueError('Region coverage differs')
        rows.append(dict(origin=origin,event_origin=origin-label['age'],
            direction=label['direction'],age=label['age'],horizon=h,
            label_index=label['label_index'],prior_count=count,prior_origins=past,
            estimate=w,residual=y,error=w-y))
    return rows


def endpoint_split(held_baseline,correction,factual,realised_residual,branch_actual):
    """Signed identity; absolute component MAE is not causal error attribution."""
    actual_baseline=factual-realised_residual
    label_error=correction-realised_residual
    model_command_contrast=held_baseline-actual_baseline
    physical_command_contrast=branch_actual-factual
    command_gap=model_command_contrast-physical_command_contrast
    total=held_baseline+correction-branch_actual
    if not np.allclose(total,label_error+command_gap,atol=3e-12,rtol=0):raise ValueError('Endpoint identity does not close')
    return dict(total=total,label_error=label_error,command_gap=command_gap,
                model_command_contrast=model_command_contrast,physical_command_contrast=physical_command_contrast)


def memory_split(samples,target,estimate):
    """Exact RLS sample weights; signed differences, not causal MAE shares."""
    weights=np.zeros(len(samples));cov=10.
    for i in range(len(samples)):
        k=cov/(.999+cov);weights*=1-k;weights[i]+=k;cov=(cov-k*cov)/.999
    reconstructed=np.einsum('i,in->n',weights,np.asarray(samples))
    if not np.allclose(reconstructed,estimate,atol=3e-12,rtol=0):raise ValueError('Memory weights do not reconstruct estimate')
    components=weights[:,None]*(np.asarray(samples)-target)
    prior=-(1-weights.sum())*target
    if not np.allclose(components.sum(axis=0)+prior,estimate-target,atol=3e-12,rtol=0):raise ValueError('Memory split does not close')
    return dict(weights=weights.tolist(),zero_prior_weight=float(1-weights.sum()),
        sample_difference_metrics=[metric(x) for x in components],zero_prior_difference=metric(prior),
        signed_sample_differences=components.tolist(),signed_zero_prior_difference=prior.tolist())


def mapping():
    # Initialization only, no reset/step/rollout, no model or frozen source edit.
    import os,sys
    from run_round2_room_dynamics import load_module
    sys.path.insert(0,str(ROOT));os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    from round2_room_dynamics import PublicRoomFeatures
    load_module('event_mapping_frozen_check',ROOT/'run_round2_baselines.py').check(ROOT)
    folder=ROOT/'smart_buildings/training_scenarios/building_train_8/denver_6'
    env=ev.load_hybrid_environment(folder/'config.gin')
    meta=ev.create_building_meta_data(env,folder)
    policy=load_module('event_diagnostic_V12',ROOT/'policies/V12.py').FinalPolicy(meta,env.action_spec())
    extractor=PublicRoomFeatures(policy);sim=env.building.simulator
    regions=[dict(index=i,vav_id=v,ahu_id=c.get('ahu_id'),
        physical_rooms=list(sim.hvac.get_zones_for_vav(v))) for i,(v,_,_,c) in enumerate(extractor.zones)]
    write(OUT/'region_mapping.json',dict(status='initialized_no_rollout',regions=regions,
        source_sha256=sha(__file__),manifest_sha256=sha(ROOT/'manifest.json')))
    print('REGION_MAPPING_COMPLETE',len(regions),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mapping',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mapping:mapping();return
    folders={n:REPO/'experiments/round2/analysis'/n for n in
             ('schedule_forcing','directional_heads','hybrid_forecast/active_branches')}
    files=dict(review=INPUT/'verified_review.json',protocol=INPUT/'protocol.json',
        curve=INPUT/(CASE+'.json'),arrays=INPUT/(CASE+'.npz'),mapping=OUT/'region_mapping.json')
    files.update({n:folder/(CASE+('.npz' if n=='schedule_forcing' else '.json')) for n,folder in folders.items()})
    review=json.loads(files['review'].read_text());data=json.loads(files['curve'].read_text())
    if review['status']!='complete_verified' or sha(files['curve'])!=review['inputs'][CASE]['json'] or sha(files['arrays'])!=review['inputs'][CASE]['arrays']:raise ValueError('Curve review provenance differs')
    if sha(files['protocol'])!=review['protocol_sha256']:raise ValueError('Protocol differs')
    curve_protocol=json.loads(files['protocol'].read_text())
    locked=curve_protocol['old_inputs'][CASE]
    if sha(files['schedule_forcing'])!=locked['shared_arrays'] or sha(folders['schedule_forcing']/(CASE+'.json'))!=locked['shared']:raise ValueError('Shared comparator differs')
    if sha(files['directional_heads'])!=locked['directional']:raise ValueError('Directional comparator differs')
    original_protocol=json.loads((folders['schedule_forcing']/'protocol.json').read_text())
    if sha(files['hybrid_forecast/active_branches'])!=original_protocol['old_inputs'][CASE]['active']:raise ValueError('Physical branch targets differ')
    mapped=json.loads(files['mapping'].read_text())
    if mapped['source_sha256']!=sha(__file__) or mapped['manifest_sha256']!=sha(ROOT/'manifest.json'):raise ValueError('Mapping provenance differs')
    with np.load(files['arrays'],allow_pickle=False) as a,np.load(files['schedule_forcing'],allow_pickle=False) as old:
        validate_learning(data,a,old['age_mode'])
        rows=delayed_errors(data['labels'],a['weights'].shape)
        zones=a['weights'].shape[-1]
        if len(mapped['regions'])!=zones:raise ValueError('Mapping region count differs')
        # h1 predictions and realised labels must agree with the frozen point trace.
        for r in rows:
            if r['horizon']!=1:continue
            i=r['origin']-1
            if not np.allclose(r['error'],a['predictions'][i,2]-old['targets'][i],atol=3e-12,rtol=0):raise ValueError('Event point prediction differs')
            if not np.allclose(r['residual'],old['targets'][i]-a['predictions'][i,0],atol=3e-12,rtol=0):raise ValueError('Event baseline label differs')
        checkpoint=[r for r in rows if r['origin']==865]
        w=np.asarray(data['checkpoint']['weights'])[0,0]
        if len(checkpoint)!=7 or any(not np.array_equal(w[r['horizon']-1],r['estimate']) for r in checkpoint):raise ValueError('Origin estimate differs from checkpoint')
        factual=old['targets'][870].copy() # received872 = physical871, 30min after physical865
        label=next(r for r in checkpoint if r['horizon']==7)
        raw_predictions=a['predictions'].copy();targets=old['targets'].copy()
    events=[]
    for origin in sorted({r['event_origin'] for r in rows}):
        group=[r for r in rows if r['event_origin']==origin]
        # Headline age0; all7ages remain in detailed evidence.
        selected=[r for r in group if r['age']==0]
        events.append(dict(event_origin=origin,direction='on' if selected[0]['direction']==0 else 'off',
            prior_count=selected[0]['prior_count'],cells=len(group),
            horizons=[dict(minutes=(r['horizon']-1)*5,mean_residual_K=float(r['residual'].mean()),
                residual=metric(r['residual']),prequential_error=metric(r['error'])) for r in selected]))
    active=json.loads(files['hybrid_forecast/active_branches'].read_text())
    shared=json.loads((folders['schedule_forcing']/(CASE+'.json')).read_text())
    files['shared_paths']=folders['schedule_forcing']/(CASE+'.json')
    splits=[];curve_errors=[];shared_errors=[]
    for j,trial in enumerate(active['trials']):
        actual=np.asarray(trial['actual'])[-1];paths=np.asarray(data['paths'][j])
        decomposition=endpoint_split(paths[0,-1],w[6],factual,label['residual'],actual)
        error=paths[2,-1]-actual
        if not np.allclose(error,decomposition['total'],atol=3e-12,rtol=0):raise ValueError('Saved branch does not match split')
        se=np.asarray(shared['branches'][j]['forecast'])[-1]-actual
        curve_errors.append(error);shared_errors.append(se)
        splits.append(dict(name=trial['name'],metrics={n:metric(v) for n,v in decomposition.items()},
            signed_by_region={n:v.tolist() for n,v in decomposition.items()}))
    ce=np.array(curve_errors);se=np.array(shared_errors)
    delta=abs(ce).mean(axis=0)-abs(se).mean(axis=0)
    ranking=[]
    for i in np.argsort(-delta,kind='stable'):
        ranking.append(dict(**mapped['regions'][i],curve=metric(ce[:,i]),shared=metric(se[:,i]),
            absolute_error_change_K=float(delta[i]),label_error_K=float(label['error'][i]),
            realised_residual_K=float(label['residual'][i]),learned_correction_K=float(w[6,i])))
    past_on=[r for r in rows if r['direction']==0 and r['age']==0 and r['horizon']==7 and r['origin']<865]
    if [r['origin'] for r in past_on]!=[289,577]:raise ValueError('Unexpected prior onsets')
    y1,y2=[r['residual'] for r in past_on];y3=label['residual']
    memory=memory_split([y1,y2],y3,w[6])
    current_errors=raw_predictions[864,2]-targets[864]
    result=dict(status='complete_verified',source_sha256=sha(__file__),inputs={n:dict(path=str(v.relative_to(REPO)),sha256=sha(v)) for n,v in files.items()},
        case=CASE,event_summary=events,
        coverage=dict(events=len(events),labels=len(rows),regions=zones,checkpoint_prior_events=2),
        checkpoint=dict(current_state_error=metric(current_errors),realised_command_horizon_error=metric(label['error']),
            prior_h7_residual_difference=metric(y2-y1),third_minus_first=metric(y3-y1),third_minus_second=metric(y3-y2),
            negative_residual_regions=[int((y<0).sum()) for y in (y1,y2,y3)],memory_split=memory),
        endpoint=dict(curve=metric(ce),shared=metric(se),regressed_regions=int((delta>0).sum()),
            improved_regions=int((delta<0).sum()),top5_positive_excess_share=float(np.maximum(delta[np.argsort(-delta)[:5]],0).sum()/np.maximum(delta,0).sum())),
        decomposition=splits,regions=ranking,
        labels=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items()} for r in rows],
        scope='Post-hoc audit of one exposed Denver prefix: VAV sensing regions (not arbitrary individual grid cells). Prior two events are training associations, third event is reused diagnostic. Signed endpoint identity includes factual rounded receivedT and frozen held-command branches. Absolute component MAEs do not sum and are not causal mediation. No model/control/gates changed, no new validation or notebook.')
    write(OUT/'verified_review.json',result)
    plot(result)
    print(json.dumps({k:result[k] for k in ('coverage','checkpoint','endpoint','event_summary')},indent=2))


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for e in result['event_summary']:
        if e['direction']=='on':axes[0].plot([h['minutes'] for h in e['horizons']],
            [h['prequential_error']['mae_K'] for h in e['horizons']],marker='o',label=f"Onset {e['event_origin']}, {e['prior_count']} prior")
    axes[0].set(xlabel='Physical forecast horizon (min)',ylabel='MAE (K)',title='Age-zero origins, realised command histories');axes[0].legend(fontsize=8)
    top=result['regions'][:10];xs=np.arange(len(top))
    axes[1].bar(xs-.18,[r['shared']['mae_K'] for r in top],width=.36,label='Previous shared')
    axes[1].bar(xs+.18,[r['curve']['mae_K'] for r in top],width=.36,label='Horizon residual')
    axes[1].set_xticks(xs,[r['vav_id'] for r in top],rotation=55,ha='right')
    axes[1].set(ylabel='30-min MAE over 3 branches (K)',title='Regions ranked by excess absolute error');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.savefig(OUT/'denver_event_regions.png',dpi=180);fig.savefig(OUT/'denver_event_regions.pdf');plt.close(fig)


if __name__=='__main__':main()

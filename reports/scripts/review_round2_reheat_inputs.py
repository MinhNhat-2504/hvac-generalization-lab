"""Verify read-only replay and inspect actual logged nonlinear input design."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write
from round2_online_reheat import OnlineReheat,SHAPES
from round2_reheat_recorder import conditional_design

OUT=REPO/'experiments/round2/analysis/reheat_input_trace'


def main():
    plan=json.loads((OUT/'trace_protocol.json').read_text());audit=json.loads((OUT/'recorder_review.json').read_text())
    for n,digest in plan['sources'].items():
        if sha(REPO/'reports/scripts'/n)!=digest:raise ValueError('Recorder source differs '+n)
    if audit['protocol_sha256']!=sha(OUT/'trace_protocol.json') or audit['arrays_sha256']!=sha(OUT/'public_trace.npz'):raise ValueError('Recorder evidence differs')
    parent=REPO/'experiments/round2/analysis/online_reheat'/(plan['case']+'.npz')
    if sha(parent)!=plan['parent_arrays_sha256']:raise ValueError('Parent differs')
    rows=[]
    with np.load(OUT/'public_trace.npz',allow_pickle=False) as a,np.load(parent,allow_pickle=False) as p:
        ix=a['index'];dose=a['dose'];t=a['temperature'];strata=a['stratum'];raw=a['raw'];bg=a['background'];n=t.shape[1]
        if not np.array_equal(ix,np.arange(1,1152)) or not np.array_equal(a['label_index'][:-1],ix[:-1]+1) or a['label_index'][-1]!=-1:raise ValueError('Causal label coverage differs')
        if not np.array_equal(a['label_temperature'][:-1],t[1:]):raise ValueError('Labels differ from next received sensor')
        if not np.array_equal(dose[:,:,:,:3],np.broadcast_to(dose[:,:,0:1,:3],dose[:,:,:,:3].shape)):raise ValueError('Nuisance input differs across experts')
        flow,valve,supply,water,pressure=np.moveaxis(raw,-1,0);gap=np.maximum(water-supply,0);hydraulic=valve*np.sqrt(pressure)
        expected=np.zeros_like(dose[:,:,:,3]);expected[:,:,0]=np.where(flow>0,hydraulic*gap/50,0.)
        for j,(alpha,cap) in enumerate(SHAPES,1):expected[:,:,j]=np.minimum(np.minimum(alpha*hydraulic*gap,flow*gap),flow*np.maximum(cap-supply,0.))/10
        dose_error=float(np.max(abs(expected-dose[:,:,:,3])))
        if dose_error>1e-12:raise ValueError('Public dose reconstruction differs')
        # Replay learner from public received labels/doses only, outside simulator.
        # Check snapshots rather than keeping every large covariance matrix.
        model=OnlineReheat(n);snapshots=dict(zip(a['covariance_snapshot_index'],a['covariance_snapshots']))
        for k,i in enumerate(ix):
            model.observe(t[k],int(i))
            for name,logged in (('gain',a['origin_gain'][k]),('loss',a['origin_loss'][k])):
                if not np.array_equal(getattr(model,name),logged):raise ValueError('Pre-label learner state differs '+name)
            if i in snapshots and not np.array_equal(model.cov,snapshots[i]):raise ValueError('Covariance snapshot reconstruction differs')
            model.queue(t[k],dose[k,:,0,:3],dose[k,:,:,3],strata[k],int(i))
        for name in ('gain','loss','cov','count','excited'):
            key='terminal_covariance' if name=='cov' else 'terminal_'+name
            if not np.array_equal(getattr(model,name),a[key]):raise ValueError('Terminal learner state differs '+name)
        loss=a['origin_loss'][:,:,1:];w=np.exp(np.maximum(-(loss-loss.min(axis=2,keepdims=True))/.01,-700));w/=w.sum(axis=2,keepdims=True)
        if not np.array_equal(w,a['weights']):raise ValueError('Pre-label weight reconstruction differs')
        ready=p['ready'];expert_delta=a['expert_temperature']-t[:,:,None]
        pred=t+np.sum(w*expert_delta[:,:,1:],axis=2)
        error=float(np.max(abs(pred[ready]-p['predictions'][:,4][ready])))
        if error>1e-10:raise ValueError('Expert readout reconstruction differs')
        for z in range(n):
            eligible=a['eligible'][1:,z] & (a['label_index'][1:]>0) & (ix[1:]>=288) & (strata[1:,z,1]>0) & (strata[1:,z,2]>0)
            eligible &= (dose[1:,z,0,3]>1e-10)|(dose[:-1,z,0,3]>1e-10)
            h=np.diff(dose[:,z,1:,3],axis=0)[eligible]
            nonheat=np.diff(dose[:,z,0,:3],axis=0)[eligible]
            b=bg[:,z,[1,2,3,4,5,7]]
            expanded=np.column_stack([nonheat,np.diff(b,axis=0)[eligible],b[1:][eligible]])
            rows.append(dict(region=z,nonheat_conditioned=conditional_design(h,nonheat),
                history_conditioned=conditional_design(h,expanded)))
        effective=1/np.sum(w*w,axis=2)
        trace_summary=dict(queued_frames=len(ix),consumed_labels=int(np.sum(a['label_index']>0)),
            covariance_snapshots_exact=len(snapshots),terminal_gain_loss_covariance_count_exact=True,
            public_dose_max_error=dose_error,expert_readout_max_error_K=error,
            active_effective_shapes_median=float(np.median(effective[ready])))
    summaries={}
    for label in ('nonheat_conditioned','history_conditioned'):
        supported=[r[label] for r in rows if r[label]['status']=='descriptive_conditional_design']
        summaries[label]=dict(supported_regions=len(supported),
            median_remaining_shape_energy_fraction=float(np.median([np.median(r['residual_energy_fraction']) for r in supported])) if supported else None,
            median_residual_rank=float(np.median([r['residual_shape_rank'] for r in supported])) if supported else None,
            regions_with_positive_proportional_pairs=sum(r['proportional_residual_pairs']>0 for r in supported),
            median_positive_proportional_pairs=float(np.median([r['proportional_residual_pairs'] for r in supported])) if supported else None)
    result=dict(status='complete_verified',source_sha256=sha(__file__),trace_protocol_sha256=sha(OUT/'trace_protocol.json'),
        recorder_review_sha256=sha(OUT/'recorder_review.json'),arrays_sha256=sha(OUT/'public_trace.npz'),
        checks=trace_summary,design=summaries,regions=rows,
        scope='One exposed Denver7 exact replay; posthoc working-model input geometry. Conditional rank and proportional columns do not identify physical threshold, background cause or generalization. No learner/control/grid/gate revision, no new score/comfort/notebook.')
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(checks=trace_summary,design=summaries),indent=2))


if __name__=='__main__':main()

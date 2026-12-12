"""Report causal public history and all descriptive neighbor lists."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_round2_operating_history import OUT,ARRIVAL,REPO,read,write,sha

def main():
    r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json');assert audit['review_sha256']==sha(OUT/'verified_review.json')
    old=read(ARRIVAL/'verified_review.json');key='building_train_7__phoenix_3@865';rec=r['records'][key];stats=dict(zip(rec['feature_names'],rec['summaries']['60']))
    doses=[d for d in old['doses'] if d['state']==key];fps=[d for d in doses if d['cells']['amplitude_only']=='fp'];assert len(doses)==8 and len(fps)==5
    assert all(r['neighbors'][d['dose']]['with_history'][0]['active'] for d in fps)
    lines=['# Public operating-history support for flat and responsive local doses','',r['scope'],'',
        '**Read-only diagnosis: no classifier fitted, no vote/threshold/prediction changed, no new rollout or V13.** All matching labels are annotated after neighbors are selected. History support is not a new model performance result.','',
        '## Data and causal availability','',
        'All27stored public prefixes support46checkpoint histories and307doses across9buildings. Each history is truncated at the decision index and whitelisted; current next-returned temperature, future suffixes, branch outcomes and private telemetry are excluded. Fourteen summaries at30/60/180min plus all37last public frames are retained. Event increments at t+1/t+2 use only observations already received by the query origin.464natural valve-change events are descriptive and overlap across checkpoints.','',
        'Raw q is a command/pressure/AHU-capacity FLOW PROXY; supply is min(SATcommand,estimatedmixedair), not a measured SAT. Water is a public header-temperature SENSOR. Pressure and valve are commanded values. AHU fan command uses the frozen V12 public AHU numeric-position mapping; it is not actual fan speed. The prefix does not separately retain actual delivered room flow, direct SAT observations or damper history, so those cannot be silently reconstructed as measured data.','',
        '## Concentrated Phoenix arrival state','',
        f'For{key}, the60min window contains13samples: valve mean{stats["valve_mean"]:.8f}, std{stats["valve_std"]:.8f}, zero fraction{stats["valve_zero_fraction"]:.8f} (6/13), total variation{stats["valve_total_variation"]:.8f}. Fan-command and pump-on fractions are both1.0. Flow proxy stays0.06324555m3/s; supplyproxy rises{stats["supply_proxy_change"]:.8f}K, publicwater falls{stats["water_sensor_change"]:.8f}K, receivedroomtemperature changes{stats["received_temperature_change"]:.8f}K. Comfort changes once and observedheadcount changes0->1.','',
        'There are8natural valve-change events above0.01over the predeclared180min history:5increases and3decreases. Seven have unchanged public mode/headcount and pump/fan commands around the event, but supply/water can still drift. For example index860 increases valve by0.054148 and has received-temperature second difference+0.629120K; index861 increases by0.039283 yet has second difference-0.178497K. These are adjacent correlated closed-loop observations, not isolated actuator effects or a saturation threshold.','',
        'All8counterfactual candidate doses at index865 share the SAME past history. History alone therefore cannot classify candidate directions; it must interact with current reference/candidate action and operating conditions. The reference is0.084839; the known post-test dose labels include flat increases and responding larger closures. Those future labels are not used as history features.','',
        '## All eight dose-neighbor summaries at the concentrated state','',
        'Every query excludes its entire building from the scale estimates and all neighbors. Current-size metric uses15public coordinates; history metric appends14fixed60min summaries. RMSdistance and top3distinct-state matching are fixed. Numeric distances across different dimensions are not directly comparable as calibrated support probabilities.','',
        '| Dose | Observed class | Current nearest state | Active | History nearest state | Active |','|---|---|---|---|---|---|']
    for d in sorted(doses,key=lambda d:d['delta']):
        n=r['neighbors'][d['dose']];first=n['current_size'][0];second=n['with_history'][0]
        lines.append('| '+d['dose'].rsplit('@',1)[1]+' | '+d['cells']['amplitude_only']+' | '+first['state']+' | '+str(first['active'])+' | '+second['state']+' | '+str(second['active'])+' |')
    lines+=['','All5false-positive doses still have an active closest neighbor after history augmentation, most immediately building5/Fairbanks5@865. Its60min history has valve-zero fraction1/13, total variation0.232478, supplyrise1.150024K and waterchange-0.531189K, versus6/13,0.586391,+1.608337,-3.136444K at the query. Histories differ, but this fixed pooled descriptor does not isolate the flat candidate region. This does NOT prove all public histories uninformative or insufficient, nor establish an improved/rejected classifier; no new classifier was evaluated.','',
        '## Every checkpoint history summary','',
        '| State | Window | Valve zero fraction | Valve variation | Supply proxy change K | Water sensor change K | Received temperature change K |','|---|---|---:|---:|---:|---:|---:|']
    for key,rec2 in r['records'].items():
        ss=dict(zip(rec2['feature_names'],rec2['summaries']['60']));lines.append('| '+key+' | '+rec2['window']+' | '+' | '.join(f'{ss[n]:.6f}' for n in ('valve_zero_fraction','valve_total_variation','supply_proxy_change','water_sensor_change','received_temperature_change'))+' |')
    lines+=['','## Integrity and next decision','',
        'Three new tests pass. Independent audit reconstructs46public histories and all30/60/180minstatistics/events, poisons all future/private fields at eachcheckpoint to verify invariance, reproduces614neighbor lists with whole-building exclusion, and verifies unchanged parent current-size normalization. All parent model/forecast/data hashes remain unchanged. No CIs/pvalues from repeated dose/horizon/event rows.','',
        'Next useful hypothesis is action-conditioned local response/headroom learned causally from past public events, with explicit protection against changing supply/water/background and an uncertainty/abstention path. Before adding another expert, compare this design against the previously failed online scale/saturation learners. Pooled history statistics alone, a whole-state fan/heat-off gate, or thresholds chosen from the five known false positives are not supported fixes. Any actual model revision needs a new fixed development protocol then separate frozen fresh confirmation.']
    (REPO/'reports/ROUND2_OPERATING_HISTORY_SUPPORT_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    a=np.array(rec['past37'])[-13:];minutes=(a[:,0]-rec['origin'])*5;fig,axes=plt.subplots(3,1,figsize=(6.5,4.5),sharex=True,layout='constrained')
    axes[0].step(minutes,a[:,2],where='post',color='#4b8bc0');axes[0].set_ylabel('Valve command');axes[0].set_title('Building 7 / Phoenix: public history before state 865',fontsize=10)
    axes[1].plot(minutes,a[:,6],color='#a54b70',label='received room T');axes[1].plot(minutes,a[:,3],color='#d38c26',label='supply proxy');axes[1].set_ylabel('Temperature (K)');axes[1].legend(frameon=False,fontsize=8,ncol=2)
    axes[2].plot(minutes,a[:,4],color='#2d8b65',label='public water sensor');axes[2].set_ylabel('Water (K)');axes[2].set_xlabel('Minutes relative to checkpoint');axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.axvline(0,color='#999999',linewidth=.6)
    for ext in ('png','pdf'):fig.savefig(OUT/('public_history.'+ext),dpi=170)
    plt.close(fig)
    write(OUT/'report_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),figure_sha256=sha(OUT/'public_history.pdf'),phoenix60min=stats,fp_doses=5,history_nearest_active_for_all_five=True,visual_review='pending'))

if __name__=='__main__':main()

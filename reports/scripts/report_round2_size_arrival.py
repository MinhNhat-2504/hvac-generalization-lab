"""All-group report and focused, explicitly post-hoc arrival figures."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_round2_size_arrival import OUT,REPO,read,write,sha,VARIANTS

def main():
    r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json');assert audit['review_sha256']==sha(OUT/'verified_review.json')
    arrival=[d for d in r['doses'] if d['window']=='arrival'];counts={n:{c:sum(d['cells'][n]==c for d in arrival) for c in ('tp','fn','fp','tn')} for n in VARIANTS}
    fp=[d for d in arrival if d['cells']['amplitude_only']=='fp'];fpstates=sorted(set(d['state'] for d in fp));assert len(fp)==5 and fpstates==['building_train_7__phoenix_3@865']
    primaryfp=[d for d in arrival if d['cells']['primary']=='fp'];assert len(primaryfp)==7
    main=r['groups']['window:arrival'];v=main['variants'];st=r['groups']['arrival|state:'+fpstates[0]]
    selected=sorted([d for d in arrival if d['state']==fpstates[0]],key=lambda d:d['delta'])
    assert len(selected)==8 and all(np.max(np.abs(d['truth_K']))==0 for d in fp)
    summary=dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),
        arrival=dict(doses=len(arrival),states=len(set(d['state'] for d in arrival)),buildings=len(set(d['building'] for d in arrival)),confusions=counts),amplitude_only_fp_states=fpstates,
        amplitude_only_error_shares={c:p['error_K']/v['amplitude_only']['mae_K'] for c,p in v['amplitude_only']['cells'].items()},
        primary_error_shares={c:p['error_K']/v['primary']['mae_K'] for c,p in v['primary']['cells'].items()},
        scope='Post-test explanatory accounting only. MAE of public temperature CONTRAST prediction is not occupied comfort loss. Signed local asymmetry is observed at this checkpoint, not a proven physical saturation mechanism or general controller rule.',visual_review='pending')
    lines=['# Remaining arrival errors after public-size development','',r['scope'],'',
        '**No fit, threshold change, model/prediction overwrite, new simulation or V13.** This is post-test diagnosis, not new confirmation.','',
        f'Arrival includes {len(arrival)} unique doses at {summary["arrival"]["states"]} checkpoints across9buildings. Full-curve active labels are assigned before slicing horizons: a zero short-horizon effect can still belong to an active dose. All118groups and two weighting schemes are retained in the verified JSON. Group MAEs are recomputed with equal building weights; subgroup means are not additive.','',
        '## Arrival error accounting (K)','',
        '| Variant | MAE | TP amplitude error | FN error | FP error | TP excess vs zero | FP excess vs zero |','|---|---:|---:|---:|---:|---:|---:|']
    for n,p in v.items():lines.append('| '+n+' | '+' | '.join(f'{value:.8f}' for value in [p['mae_K'],p['cells']['tp']['error_K'],p['cells']['fn']['error_K'],p['cells']['fp']['error_K'],p['cells']['tp']['excess_K'],p['cells']['fp']['excess_K']])+' |')
    lines+=['',f'Zero-effect arrival MAE={main["zero_mae_K"]:.8f}K. In amplitude-only, FN accounts for{100*summary["amplitude_only_error_shares"]["fn"]:.2f}%of absolute error, TP{100*summary["amplitude_only_error_shares"]["tp"]:.2f}%andFP{100*summary["amplitude_only_error_shares"]["fp"]:.2f}%. FN/TN excess versuszero is exactly0; they are not the source of deterioration versuszero. TP amplitudes provide a net benefit ({v["amplitude_only"]["cells"]["tp"]["excess_K"]:.8f}K), outweighed by FP ({v["amplitude_only"]["cells"]["fp"]["excess_K"]:.8f}K).','',
        f'All5amplitude-only false positives occur at ONE state {fpstates[0]}, not5independent state failures. Their public contrasts are exactlyzero at all6horizons. The joint size gate adds2false positives at0404/Phoenix@1443; arrival confusion changes14TP/6FN/5FP/157TN to16TP/4FN/7FP/155TN. Better recall alone therefore does not establish lower error.','',
        '## Every arrival building (MAE K)','',
        '| Building | Zero | Matched | Gate only | Amplitude only | Primary |','|---|---:|---:|---:|---:|---:|']
    for k,g in r['groups'].items():
        if k.startswith('arrival|building:'):lines.append('| '+k.split(':',1)[1]+' | '+' | '.join(f'{val:.8f}' for val in [g['zero_mae_K']]+[g['variants'][n]['mae_K'] for n in VARIANTS])+' |')
    lines+=['','At original building5/Fairbanks arrival, size amplitude still beatszero but reduces the benefit versusmatched (0.01641249->0.02549658K at building level), with36active TP horizon predictions all underestimating magnitude. At building7,12active TP horizon predictions all overestimate magnitude. There are no wrong-sign TP predictions on non-negligible arrival effects in either amplitude-only orprimary; correct sign does not mean correct dose response.','',
        '## All signed doses at the concentrated Phoenix state','',
        'Area=76.96m2, estimatedflow=0.06324555m3/s, referencevalve=0.08483884. Flow is a proxy, not deliveredflow. The state includes flat increases and a sufficiently large closure with a substantial response; therefore a whole-state heat-off rule would also discard real response.','',
        '| Delta valve | Matched cell | Primary cell | True effect30min K | Size amplitude30min K |','|---:|---|---|---:|---:|']
    for d in selected:lines.append(f'| {d["delta"]:.8f} | {d["cells"]["matched"]} | {d["cells"]["primary"]} | {d["truth_K"][-1]:.8f} | {d["amplitudes_K"]["size"][-1]:.8f} |')
    lines+=['','At this checkpoint the four increases andminus0.01are flat, minus0.025is weak andminus0.05/closuretozero respond. The model gives equal/opposite amplitude for plus/minus0.01, and predicts up to+0.86778K at30min forplus0.10despitezero observedcontrast. Area scaling does not encode the local directional plateau. This resembles an effective one-sided response region, but no coil saturation, delivered-flow mechanism, deadband threshold or causal plant explanation is identified by this read-only analysis.','',
        '## Every predefined arrival direction, magnitude and horizon','',
        '| Group | Zero | Matched | Gate only | Amplitude only | Primary |','|---|---:|---:|---:|---:|---:|']
    for k,g in r['groups'].items():
        if k.startswith(('arrival|direction:','arrival|dose_bin:','arrival|horizon:')):lines.append('| '+k+' | '+' | '.join(f'{val:.8f}' for val in [g['zero_mae_K']]+[g['variants'][n]['mae_K'] for n in VARIANTS])+' |')
    lines+=['','Bins use actual delivered floating-point deltas and locked numeric cutpoints0.025/0.05, not nominal arm names. Every horizon remains worse thanzero for amplitude-only andprimary; the failure is not isolated to30min.','',
        f'Exact symmetric2x2 arrival accounting: gate effect={main["symmetric_2x2_gate_effect_K"]:.8f}K; amplitude effect={main["symmetric_2x2_amplitude_effect_K"]:.8f}K; sum={main["primary_minus_matched_K"]:.8f}K primary-minusmatched. This averages both algebraic attribution orders and does not identify a causal mechanism. Checkpoint-balanced sensitivity retains failure:zero0.02115072,amplitudeonly0.02611092,primary0.02380143K.','',
        'Three accounting tests and independent audit of118groups, bothweightings, full-curve labels, everydose/profile, allcellcontributions/sign/magnitude counts and2x2identities pass. Parent forecasts and model hashes remain unchanged.','',
        'Next: inspect the public operating-state/history support of the flat-increase versus responding-closure doses before revising the response gate. Keep positive and negative actions distinct; do not blacklist a building/state, globally suppress reheat, raise a threshold using these labels, or claim identified physical saturation. Any revised forecast needs fixed-budget development and separately locked fresh confirmation.']
    (REPO/'reports/ROUND2_SIZE_ARRIVAL_DIAGNOSIS_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(8.,3.1),layout='constrained')
    h=np.array([5,10,15,20,25,30])
    axes[0].plot(h,[r['groups']['arrival|horizon:'+str(v)]['zero_mae_K'] for v in h],color='#888888',label='zero')
    for name,color in (('matched','#d38c26'),('amplitude_only','#2d8b65'),('primary','#a54b70')):axes[0].plot(h,[r['groups']['arrival|horizon:'+str(v)]['variants'][name]['mae_K'] for v in h],color=color,label=name)
    axes[0].set(xlabel='Horizon (min)',ylabel='Arrival contrast MAE (K)');axes[0].legend(frameon=False,fontsize=7)
    x=[d['delta'] for d in selected];axes[1].plot(x,[d['truth_K'][-1] for d in selected],'o-',color='black',label='observed contrast')
    axes[1].plot(x,[d['amplitudes_K']['size'][-1] for d in selected],'s--',color='#2d8b65',label='size amplitude, ungated')
    axes[1].axhline(0,color='#aaaaaa',linewidth=.7);axes[1].set(xlabel='Delivered valve delta',ylabel='30-minute contrast (K)',title='Building 7 / Phoenix, state 865');axes[1].legend(frameon=False,fontsize=7)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):fig.savefig(OUT/('arrival_diagnosis.'+ext),dpi=180)
    plt.close(fig);summary['figure_sha256']=sha(OUT/'arrival_diagnosis.pdf');write(OUT/'report_summary.json',summary)

if __name__=='__main__':main()

"""Independent command-block and replay audit of the fixed path experiment."""
import json
import math
from pathlib import Path
import statistics as st
from round2_sat_flow_paths import OUT,SOURCE,REPO,ARMS,sha,write,factorial_effects


def audit(d,source,case,ph,smoke=False):
    if d['status']!='complete_verified' or d['case']!=case or d['protocol_sha256']!=ph or d['source_sha256']!=sha(source):raise ValueError('Case/source differs')
    original=json.loads(source.read_text());arms=d['arms']
    if set(arms)!=set(ARMS):raise ValueError('Missing branch')
    sat=set(d['sat_indices']);flow=set(d['flow_indices'])
    if not sat or not flow or sat&flow:raise ValueError('Invalid command blocks')
    rows0=original['arms']['control']['rows'];outside=[];activation={'sat_path_steps':0,'flow_path_steps':0}
    for i,(c,t) in enumerate(zip(original['arms']['control']['fingerprints'],original['arms']['occupied_hot']['fingerprints'])):
        c,t=c['action'],t['action']
        activation['sat_path_steps']+=int(any(c['continuous_action'][j]!=t['continuous_action'][j] for j in sat))
        activation['flow_path_steps']+=int(any(c['continuous_action'][j]!=t['continuous_action'][j] for j in flow))
        combined=[t['continuous_action'][j] if j in sat|flow else v for j,v in enumerate(c['continuous_action'])]
        if combined!=t['continuous_action'] or c['discrete_action']!=t['discrete_action']:outside.append(i)
    if outside!=d['remaining_control_different_steps']:raise ValueError('Other controls incorrectly attributed')
    for name,a in arms.items():
        if any(len(a[k])!=case['steps'] for k in ('rows','fingerprints','telemetry')):raise ValueError('Incomplete trajectory')
        reference=original['arms']['occupied_hot' if name=='treatment_anchor' else 'control']
        if name in ('control','sham','treatment_anchor'):
            for key in ('rows','fingerprints'):
                if a[key]!=reference[key]:raise ValueError('Anchor replay differs '+name)
        for i,(row,fp,tele) in enumerate(zip(a['rows'],a['fingerprints'],a['telemetry'])):
            if (row[0],row[5])!=(rows0[i][0],rows0[i][5]):raise ValueError('Clock/occupancy differs')
            if not all(math.isfinite(v) for v in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Reward invalid')
            if not math.isclose(sum(tele['sides'].values()),row[2],abs_tol=1e-8):raise ValueError('Band-side closure failed')
            c=original['arms']['control']['fingerprints'][i]['action'];t=original['arms']['occupied_hot']['fingerprints'][i]['action'];actual=fp['action']
            for j,value in enumerate(actual['continuous_action']):
                take_t=name=='treatment_anchor' or (name in ('sat_path','sat_flow_paths') and j in sat) or (name in ('flow_path','sat_flow_paths') and j in flow)
                if value!=(t if take_t else c)['continuous_action'][j] or not -1<=value<=1:raise ValueError('Wrong substituted action')
            if actual['discrete_action']!=(t if name=='treatment_anchor' else c)['discrete_action']:raise ValueError('Run command changed outside its block')
            if any(not math.isfinite(x) or x<0 for v in tele['solver_air'].values() for x in (v['flow_m3s'],)):raise ValueError('Invalid solver delivery')
        am=range(0 if smoke else 144,case['steps'])
        means=dict(comfort=st.mean(a['rows'][i][2] for i in am),cold=st.mean(a['telemetry'][i]['sides']['cold'] for i in am),hot=st.mean(a['telemetry'][i]['sides']['hot'] for i in am),loss=st.mean(-r[1] for r in a['rows']))
        if any(not math.isclose(value,a[key],abs_tol=1e-12) for key,value in means.items()):raise ValueError('Summary mean differs')
    if arms['control']!=arms['sham']:raise ValueError('Sham differs')
    for arm,field in (('sat_path','sat_path_steps'),('flow_path','flow_path_steps')):
        if not activation[field] and arms[arm]!=arms['control']:raise ValueError('Inactive factor must reproduce control exactly')
    if not outside and arms['sat_flow_paths']!=arms['treatment_anchor']:raise ValueError('Complete partition should reproduce treatment')
    for field in ('comfort','cold','hot','loss'):
        if factorial_effects(arms,field)!=d['effects'][field]:raise ValueError('Effects differ')
    return dict(case=case,arms={k:{f:v[f] for f in ('comfort','cold','hot','loss')} for k,v in arms.items()},effects=d['effects'],
                activation=activation,remaining_control_different_steps=outside,first_sat_command_difference_step=d['first_sat_command_difference_step'])


def main():
    protocol=OUT/'protocol.json';plan=json.loads(protocol.read_text());ph=sha(protocol)
    if sha(REPO/'reports/scripts/round2_sat_flow_paths.py')!=plan['source_sha256'] or sha(REPO/'reports/scripts/diagnose_round2_delivered_flow.py')!=plan['helper_sha256']:raise ValueError('Locked source differs')
    if sha(SOURCE/'protocol.json')!=plan['source_protocol_sha256'] or sha(SOURCE/'verified_review.json')!=plan['source_review_sha256']:raise ValueError('Original study differs')
    smoke=json.loads((OUT/'smoke.json').read_text());audit(smoke,SOURCE/'smoke.json',smoke['case'],ph,True)
    cases=[];hashes={}
    for c in plan['cases']:
        name=c['weather']+'__'+c['day']+'.json';p=OUT/name
        cases.append(audit(json.loads(p.read_text()),SOURCE/name,c,ph));hashes[name]=sha(p)
    report=dict(status='complete_verified',scope=plan['scope'],cases=cases,result_sha256=hashes,notebook_exported=False,
                qualification='Fixed future command sequences on four exposed dates in one building. Conditional factorial effects, not deployable policy efficacy or complete causal mediation.')
    write(OUT/'verified_review.json',report)
    lines=['# SAT and flow command-path experiment','',plan['scope'],'',
        '| Case | SAT path delta | Flow path delta | Interaction | Remaining controls | Full treatment delta |',
        '|---|---:|---:|---:|---:|---:|']
    for c in cases:
        e=c['effects']['comfort'];v=' | '.join(f'{e[k]:+.8f}' for k in ('sat_path_delta','flow_path_delta','interaction','remaining_controls_delta','total_delta'))
        lines.append(f"| {c['case']['weather']} {c['case']['day']} | {v} |")
    lines+=['','All values are absolute morning weighted comfort-loss differences. Negative is better. The four columns sum to the full-treatment difference by construction; this arithmetic identity is not proof of natural causal mediation.',
        '','Flow path includes the entire later pressure/damper sequence, which can contain reductions as well as boosts. SAT path means commands, not fixed actual supply temperature. Every factorial branch retains control fan run, reheat and recirculation commands; the separate full-treatment anchor measures effects left outside those two blocks.',
        '','Both original anchors and the sham are exact in scalar, action, observation, grid, mass and boiler fingerprints. No controller was exported.']
    lines+=['','## Command-path activation','']
    for c in cases:
        lines.append(f"- {c['case']['weather']} {c['case']['day']}: {c['activation']['sat_path_steps']} SAT-different steps, {c['activation']['flow_path_steps']} flow-command-different steps, {len(c['remaining_control_different_steps'])} other-control-different steps.")
    lines+=['','A zero effect from an unchanged command block is an inactive-factor check, not evidence that the physical mechanism is generally irrelevant.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines))
    plot_effects(cases)


def plot_effects(cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(14,4),sharey=True)
    keys=('sat_path_delta','flow_path_delta','interaction','remaining_controls_delta','total_delta')
    labels=('SAT path','Flow path','Interaction','Other','Total')
    for ax,c in zip(axes,cases):
        ax.bar(range(5),[1000*c['effects']['comfort'][k] for k in keys],color=['#d95f02','#1b9e77','#7570b3','#888888','#222222'])
        ax.axhline(0,color='#444444',lw=.8);ax.set_xticks(range(5),labels,rotation=40,ha='right')
        ax.set_title(c['case']['weather']+' '+c['case']['day']+'\n'+c['case']['kind'],fontsize=10);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Morning comfort-loss difference x 1000')
    fig.suptitle('Conditional command-path effects and interaction (negative is better)',fontsize=12)
    fig.text(.5,.01,'Four reused dates, one building; fixed future commands. Components sum to total by construction; not complete causal mediation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.90));fig.savefig(OUT/'command_path_effects.png',dpi=160);fig.savefig(OUT/'command_path_effects.pdf');plt.close(fig)


if __name__=='__main__':main()

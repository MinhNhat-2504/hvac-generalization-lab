"""Public geometry availability, all correlations and explicit proxy limits."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collect_round2_public_metadata import OUT,DEPLOY,REPO,read,sha,write,check

def main():
    check();r=read(OUT/'verified_review.json');audit=read(OUT/'independent_audit.json');assert audit['review_sha256']==sha(OUT/'verified_review.json')
    # Supplemental target-ID check, independent of component size/rank audit.
    joins=0
    for case,digest in r['snapshots'].items():
        snapshot=read(OUT/(case+'.json'));trace=read(REPO/snapshot['case']['trace'])
        names=trace['public_metadata']['observation_field_names']
        for v,g in snapshot['rooms'].items():
            flow_names=[n for n in names if n.startswith(v+'_') and 'flow' in n]
            assert flow_names==[g['flow_field']], 'Unexpected direct VAV flow channel; report it explicitly'
        for s in [v for v in r['checkpoints'] if v['case']==case]:
            original=next(v for v in trace['states'] if v['index']==s['origin']);assert original['vav']==trace['vavs'][original['target']]==s['vav']
            assert original['public_origin']['raw_flow_valve_supply_water_pressure'][original['target']][0]==s['estimated_flow'];joins+=1
    assert joins==46
    active=[s for s in r['checkpoints'] if s['active_doses']];b=r['buildings'];unique_rooms=sum(v['rooms'] for v in b.values());areas=[g['area_m2'] for key in r['snapshots'] for g in read(OUT/(key+'.json'))['rooms'].values()]
    lines=['# Public room-size and airflow metadata audit','',r['scope'],'',
        '## Availability and identity','',
        f'All27reset-only snapshots pass;{unique_rooms}unique building/VAV room pairs are repeated over3weathers, giving{audit["room_snapshots"]}room snapshots. Public zone-map4connected components match the simulator-runtime pure geometry helper. A separate SciPy partition audit matches component coordinate sets without assuming the same numeric labeling across libraries. All46historical checkpoint targetVAVs match the trace temperature-order identity.','',
        'Room IDs map room_n -> VAV_n using publicAHUassignments. Use zone_map(doors closed for zone detection), not physicalfloor_plan(doors open). Arrays already stack all floors: do not multiply area by floorcount. Primary size is cellcount; area uses the public20cmgrid convention and volume uses public3mheight. Neither is effective thermal capacitance.','',
        f'All nominal flow observables are2.0m3/s. Room area ranges{min(areas):.2f}..{max(areas):.2f}m2. Nominalflow/area is therefore exactly2/area, and volume is3*area: these are not independent features. The existing12-dimensional data omit room size and omit the nominal-flow field, though its constant value can be recovered from public reset observations.','',
        'The saved q feature is a command/pressure/AHUcapacity estimate derived from public observations. It is NOT measured delivered airflow at the target room. All public VAV flow-field lists contain only the nominal setpoint channel, no direct delivered-flow sensor. Reset nominalflow cannot reconstruct actual historical roomflow. Actual heat coupling and effective capacitance remain unidentified. No private material, mass, coil or actual-flow fields are used here.','',
        '## Every active checkpoint (outcome-defined diagnostic subset)','',
        '| Checkpoint | VAV | Area m2 | Estimated q m3/s | Estimated q/area | Active doses | Gain5 | Gain10 | Gain30 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in active:
        lines.append('| '+s['state']+' | '+s['vav']+' | '+' | '.join(f'{s[k]:.6g}' for k in ('area_m2','estimated_flow','flow_per_area','active_doses','gain_5','gain_10','gain_30'))+' |')
    lines+=['','Gain = checkpoint median over active delivered doses of abs(public contrast / [q_est*max(water-SAT,0)/50*(candidate-reference)]). The source observations are aged and the drive is an approximation. These are conditional effective-response ratios, not physical coil coefficients or heat capacities. All307dose curves and all46checkpoints, including32without active response, remain in verified_review.json.','',
        '## All predefined descriptive correlations','',
        '| Group | Horizon/feature | Checkpoints or building medians | Spearman rho |','|---|---|---:|---:|']
    for group,values in r['correlations'].items():
        for name,value in values.items():lines.append('| '+group+' | '+name+' | '+str(value['n'])+' | '+('-- (constant/insufficient)' if value['spearman'] is None else f'{value["spearman"]:.6f}')+' |')
    lines+=['','## Interpretation and limits','',
        'The primary30minute gain/inversearea correlation is+0.324over14active checkpoints. It is-0.126in9original checkpoints and+0.872in5examined-new checkpoints. Building-median sensitivity is+0.762over8active buildings. Different aggregation and small repeated groups give different summaries; do not promote the most favorable coefficient to the primary result.','',
        'Estimatedflow/area has a negative pooled correlation, but q_est also appears in the denominator of the gain target: mathematical coupling can induce an association. This cannot establish that increasing flow reduces response. Nominalflow has no variation and its correlation is undefined, not zero.','',
        'Building0404usesVAV13with359.60m2 at both active checkpoints; building0401DenverusesVAV1with127.84m2. This supports testing size-aware conditioning, but does not prove size causes their forecast-error difference. Material capacity, prior thermal state, public-channel lag, estimatedflow error and later water/airfeedback are not separated by these associations.','',
        'Next development study should compare a predeclared size-aware input/drive with the current model under whole-building exclusion and allarrival/perbuilding guardrails. Do not blindly scale every forecast by1/area or infer an area exponent from these correlations. No model, threshold, forecast, controller or notebook has been changed. Four unit tests,27case/1407room SciPy audits and all307public-response joins pass.']
    (REPO/'reports/ROUND2_PUBLIC_GEOMETRY_AUDIT_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(6.3,2.8),sharex=True,layout='constrained')
    for ax,h in zip(axes,(5,30)):
        for source,label,color,marker in [('original','Original states','#8b8b8b','o'),('examined_new','Examined new states','#2f7d9b','s')]:
            rows=[s for s in active if s['source']==source];ax.scatter([s['inverse_area'] for s in rows],[s['gain_'+str(h)] for s in rows],c=color,marker=marker,label=label,s=28)
        ax.set_xscale('log');ax.set_yscale('log');ax.set_title(str(h)+' min',fontsize=10);ax.set_xlabel('Inverse public room area (1/m²)',fontsize=9);ax.spines[['top','right']].set_visible(False)
        assert all(s['gain_'+str(h)]>0 for s in active),'Zero gain requires a different display; never silently omit'
    axes[0].set_ylabel('Effective gain (K / proxy-drive)',fontsize=9);axes[0].legend(frameon=False,fontsize=7)
    for ext in ('pdf','png'):fig.savefig(OUT/('geometry_gain.'+ext),dpi=170)
    plt.close(fig)
    write(OUT/'report_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),unique_rooms=unique_rooms,target_identity_joins=joins,direct_vav_delivered_flow_channel_present=False,area_range_m2=[min(areas),max(areas)],figure_sha256=sha(OUT/'geometry_gain.pdf'),visual_review='pending'))
    print('PUBLIC_GEOMETRY_REPORT_COMPLETE',unique_rooms,joins)

if __name__=='__main__':main()

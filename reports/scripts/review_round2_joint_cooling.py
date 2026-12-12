"""Audit fixed-budget public-input held-command candidates; no export."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/joint_cooling'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_joint_report(audit):
    fields=('planning_K','hot','base_proxy','target_proxy','selected_proxy','base_flow','selected_flow')
    if len({len(audit[k]) for k in fields})!=1 or not audit['planning_K']:raise ValueError('Inconsistent joint report dimensions')
    if not -1e-8<=audit['base_sat_K']-audit['selected_sat_K']<=1.00001:raise ValueError('SAT bound violated')
    for i,hot in enumerate(audit['hot']):
        b,t,q=(audit[k][i] for k in ('base_proxy','target_proxy','selected_proxy'))
        temperature=audit['planning_K'][i];base_flow=audit['base_flow'][i];flow=audit['selected_flow'][i]
        if not all(math.isfinite(v) and v>=0 for v in (b,t,q,base_flow,flow)):raise ValueError('Invalid joint ledger')
        if not math.isclose(b,base_flow*(temperature-audit['base_sat_K']),rel_tol=1e-6,abs_tol=1e-9):raise ValueError('Base proxy reconstruction failed')
        if not math.isclose(q,flow*(temperature-audit['selected_sat_K']),rel_tol=1e-6,abs_tol=1e-9):raise ValueError('Selected proxy reconstruction failed')
        if not math.isclose(q,t,rel_tol=1e-6,abs_tol=1e-9):raise ValueError('Proxy target not delivered')
        if not hot and q>b*(1+1e-6)+1e-9:raise ValueError('Nonhot cooling increased')
        if hot and q<b*(1-1e-6)-1e-9:raise ValueError('Hot room proxy reduced')
        if flow>1.15*base_flow+1e-6:raise ValueError('Flow bound violated')


def main():
    plan=json.loads((OUT/'protocol.json').read_text());ph=sha(OUT/'protocol.json')
    if sha(REPO/'reports/scripts/round2_joint_cooling.py')!=plan['policy_sha256'] or sha(REPO/'reports/scripts/run_round2_joint_cooling.py')!=plan['source_sha256']:raise ValueError('Locked source changed')
    cases=[]
    for case in plan['cases']:
        d=json.loads((OUT/(case['weather']+'__'+case['day']+'.json')).read_text())
        if d['case']!=case or d['protocol_sha256']!=ph or d['status']!='complete_verified':raise ValueError('Invalid case')
        arms=d['arms']
        if set(arms)!={'control','disabled','joint_now','joint_memory'}:raise ValueError('Missing arm')
        with (ROOT/'results/training'/f'building_train_8__{case["weather"]}__V12.csv').open() as f:
            rows=[[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
        original=rows[case['warmup']:case['warmup']+168]
        if arms['control']['rows']!=original:raise ValueError('Control not exact original')
        for field in ('rows','fingerprints'):
            if arms['disabled'][field]!=arms['control'][field]:raise ValueError('Disabled wrapper parity failed')
        for arm in arms.values():
            if len(arm['rows'])!=168 or len(arm['fingerprints'])!=168:raise ValueError('Incomplete continuation')
            for i,row in enumerate(arm['rows']):
                if not all(math.isfinite(x) for x in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Reward invalid')
                if (row[0],row[5])!=(original[i][0],original[i][5]):raise ValueError('Exposure differs')
                a=arm['fingerprints'][i]['action']
                if any(not -1<=v<=1 for v in a['continuous_action']) or any(v not in (0,1) for v in a['discrete_action']):raise ValueError('Invalid command')
            if not math.isclose(arm['comfort'],st.mean(x[2] for x in arm['rows'][144:]),rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Wrong morning mean')
            if not math.isclose(arm['loss'],st.mean(-x[1] for x in arm['rows']),rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Wrong total mean')
            if len(arm['joint_reports'])!=arm['feedback_changes']:raise ValueError('Incomplete joint action audit')
            for audit in arm['joint_reports']:
                verify_joint_report(audit)
        summary={}
        for name,a in arms.items():
            summary[name]={m:a[m] for m in ('comfort','loss','feedback_changes','feedback_vetoes')}
            summary[name]['components14h']={field:st.mean(row[i] for row in a['rows']) for i,field in ((2,'comfort'),(3,'energy_cost'),(4,'carbon'))}
        cases.append(dict(case=case,arms=summary))
    gates={}
    for name in ('joint_now','joint_memory'):
        failed=[c for c in cases if c['case']['kind']=='failed']
        gain=1-sum(c['arms'][name]['comfort'] for c in failed)/sum(c['arms']['control']['comfort'] for c in failed)
        morning_bad=[c['case']['weather']+'/'+c['case']['day'] for c in cases if c['arms'][name]['comfort']>c['arms']['control']['comfort']+max(1e-6,.001*abs(c['arms']['control']['comfort']))]
        loss_change=sum(c['arms'][name]['loss'] for c in cases)/sum(c['arms']['control']['loss'] for c in cases)-1
        changes=sum(c['arms'][name]['feedback_changes'] for c in cases)
        gates[name]=dict(failed_morning_mean_improvement=gain,morning_regressions=morning_bad,
                         mean_14h_loss_change=loss_change,changed_handler_steps=changes,
                         passed=bool(gain>=.05 and not morning_bad and loss_change<=.005 and changes>0))
    component_means={mode:{field:st.mean(c['arms'][mode]['components14h'][field] for c in cases) for field in ('comfort','energy_cost','carbon')} for mode in ('control','joint_now','joint_memory')}
    component_changes={mode:{field:100*(value/component_means['control'][field]-1) for field,value in component_means[mode].items()} for mode in ('joint_now','joint_memory')}
    report=dict(status='complete_verified',scope=plan['scope'],cases=cases,gates=gates,component_means14h=component_means,component_changes_percent14h=component_changes,
                notebook_exported=False,qualification='Exposed short development only; any pass requires new full training/dev qualification.')
    (OUT/'verified_review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# Joint cooling-proxy guard screen','',plan['scope'],'',
        '| Case | Mode | Morning comfort change (%) | 14-hour total change (%) | AHU changes | Vetoes |',
        '|---|---|---:|---:|---:|---:|']
    for c in cases:
        base=c['arms']['control']
        for mode in ('joint_now','joint_memory'):
            a=c['arms'][mode]
            lines.append(f"| {c['case']['weather']} {c['case']['day']} | {mode} | {100*(a['comfort']/base['comfort']-1):+.4f} | {100*(a['loss']/base['loss']-1):+.4f} | {a['feedback_changes']} | {a['feedback_vetoes']} |")
    lines+=['','## Locked advancement gates','']
    for mode,g in gates.items():
        lines.append(f"- {mode}: {'PASS' if g['passed'] else 'FAIL'}; failed-date mean morning change {-100*g['failed_morning_mean_improvement']:+.4f}%; pooled 14-hour total change {100*g['mean_14h_loss_change']:+.4f}%; regressed dates: {', '.join(g['morning_regressions']) or 'none'}.")
        lines.append('  Four-case 14-hour weighted component changes: '+', '.join(f'{key} {value:+.4f}%' for key,value in component_changes[mode].items())+'. These are normalized reward-cost components, not physical kWh or degrees.')
    lines+=['','Control and disabled trajectories reproduce original scalar/action/observation/thermal fingerprints. Each changed AHU has a proxy ledger with independently reconstructed q*(projected_T-SAT), SAT bounds, flow bounds and nonhot proxy preservation.',
        '','The proxy uses aged received sensors and own commanded flow, not measured cooling or learned plant dynamics. The fan-work objective omits full coil/boiler effects; actual total loss is evaluated by the simulator. These short selected dates cannot qualify a notebook or establish independent transfer.',
        '','No threshold was relaxed and no notebook was exported.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(gates,indent=2))


if __name__=='__main__':main()

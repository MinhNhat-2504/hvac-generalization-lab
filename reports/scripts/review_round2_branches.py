"""Independently audit selected conditional branches and report all contrasts."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/state_branches'


def factorial(arms,metric):
    values={bits:arms['control' if bits==(0,0,0) else ''.join(map(str,bits))][metric]
            for bits in itertools.product((0,1),repeat=3)}
    # Averaged finite differences; deterministic selected-case contrasts,
    # not independent estimates or causal mediation percentages.
    effects={}
    for size in (1,2,3):
        for selected in itertools.combinations(range(3),size):
            groups={}
            for bits,value in values.items():
                group=tuple(bits[i] for i in range(3) if i not in selected)
                sign=(-1)**sum(1-bits[i] for i in selected)
                groups[group]=groups.get(group,0)+sign*value
            effects[''.join('TMB'[i] for i in selected)]=st.mean(groups.values())
    return effects


def audit_case(data,case,protocol_hash):
    if data['status']!='complete_verified' or data['case']!=case or data['protocol_sha256']!=protocol_hash:
        raise ValueError('Case identity differs')
    arms=data['arms'];expected={'control','sham','001','010','011','100','101','110','111'}
    if set(arms)!=expected:raise ValueError('Missing branches')
    if arms['control']['rows']!=arms['sham']['rows'] or arms['control']['fingerprints']!=arms['sham']['fingerprints']:
        raise ValueError('Sham mismatch')
    ref_path=ROOT/'results/training'/f'building_train_8__{case["weather"]}__V12.csv'
    with ref_path.open() as f:
        rows=[[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
    reference=rows[case['warmup']:case['warmup']+case['steps']]
    if arms['control']['rows']!=reference:raise ValueError('Original continuation differs')
    for key,arm in arms.items():
        rows=arm['rows'];fps=arm['fingerprints']
        if len(rows)!=48 or len(fps)!=48:raise ValueError('Wrong branch length')
        bits=tuple(arm['bits'])
        if bits!=((0,0,0) if key in ('control','sham') else tuple(map(int,key))):raise ValueError('Wrong factor bits')
        for i,row in enumerate(rows):
            if not all(math.isfinite(x) for x in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Invalid branch accounting')
            if row[0]!=reference[i][0] or row[5]!=reference[i][5]:raise ValueError('Branch exposure differs')
        if not math.isclose(st.mean(x[2] for x in rows[24:]),arm['comfort'],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Wrong morning mean')
        if not math.isclose(st.mean(-x[1] for x in rows),arm['loss'],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Wrong loss mean')
        if not bits[1] and fps[0]['action']!=arms['control']['fingerprints'][0]['action']:raise ValueError('Private state affected first action')
        expected_boiler=data['donor_boiler'] if bits[2] else data['recipient_boiler']
        if arm['initial_boiler_K']!=expected_boiler:raise ValueError('Wrong initial water state')
    return dict(case=case,control_comfort=arms['control']['comfort'],
                single_changes={name:dict(comfort=arms[key]['comfort'],
                     absolute_delta=arms[key]['comfort']-arms['control']['comfort'],
                     percent_change=100*(arms[key]['comfort']/arms['control']['comfort']-1))
                     for name,key in (('thermal','100'),('memory','010'),('boiler','001'),('thermal_memory','110'),('all','111'))},
                factorial_contrasts={metric:factorial(arms,metric) for metric in ('comfort','loss')},
                boiler_delta_K={k:data['donor_boiler'][k]-v for k,v in data['recipient_boiler'].items()},
                all_branch_comfort={k:v['comfort'] for k,v in arms.items()})


def main():
    protocol=OUT/'protocol.json';plan=json.loads(protocol.read_text());ph=hashlib.sha256(protocol.read_bytes()).hexdigest()
    source=REPO/'reports/scripts/branch_round2_states.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=plan['source_sha256']:raise ValueError('Intervention source changed')
    reports=[]
    for case in plan['cases']:
        path=OUT/(case['weather']+'__'+case['day']+'.json')
        reports.append(audit_case(json.loads(path.read_text()),case,ph))
    result=dict(status='complete_verified',protocol_sha256=ph,cases=reports,
                scope=plan['scope'],interpretation='Conditional selected-case effects only; no pooled CI, no deployment fix, no new independent efficacy evidence.')
    (OUT/'verified_review.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Conditional state-branch results','','All four cases, 36 continuations and original control/sham traces independently audited.','',
           '| Case | Kind | V12 original AM loss | Thermal only | Memory only | Boiler only | Thermal + memory |','|---|---|---:|---:|---:|---:|---:|']
    for d in reports:
        c=d['case'];changes=d['single_changes']
        lines.append(f'| {c["weather"]}/{c["day"]} | {c["kind"]} | {d["control_comfort"]:.8f} | {changes["thermal"]["percent_change"]:+.2f}% | {changes["memory"]["percent_change"]:+.2f}% | {changes["boiler"]["percent_change"]:+.2f}% | {changes["thermal_memory"]["percent_change"]:+.2f}% |')
    lines+=['','Changes compare each state intervention with unchanged V12, not with V10. Comfort is weighted normalized loss, not temperature.', '',
        '## Findings and limits','',
        'Phoenix June14: T substantially improves morning comfort; M or B alone worsens it. However, T means the entire air/wall grid AND mass, so this does not separate air recovery from stored mass. A thermostat or hold reset alone is not supported as a universal fix. The selected nonfailed June12 also improves under T, while M alone worsens it; nonfailed means better than V10, not globally optimal.', '',
        'Denver August30: both T and M independently improve comfort and their combination reproduces the V10 morning comfort value within floating-point reporting precision. Denver August28 control behaves differently: T worsens comfort substantially, M is inactive over this horizon and B changes energy without changing comfort. An unconditional state-reset story is contradicted by the control case.', '',
        'B on Denver August30 has identical initial tank temperature310K (only return-water differs); it is not an effective tank-temperature manipulation. Other dates have nonzero tank changes; those effects are conditional on retained device settings and previous-step burner accounting. No conclusion that boiler energy storage is irrelevant.', '',
        'All interventions retain V12 projection history, actuator settings, observation queue and unlisted state. Instantaneously transplanted temperature fields are not physically realizable actions. Contrast/interactions in verified_review.json are finite differences over eight deterministic branches, not population effects or complete causal mediation.', '',
        '## Next experiment before controller changes','',
        'Split T into air/wall grid versus thermal mass; split M into PI/water integral versus cooling-hold counters/held action. Focus on the same two failed mornings plus both nonfailed controls, preserve exact original warmup/continuation/sham gates and disclose the selected-case scope. This distinguishes an actionable hold strategy from slow mass recovery and avoids repeating a blanket morning reset that harms controls. No extra run launched by this review.','',plan['scope']]
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':main()

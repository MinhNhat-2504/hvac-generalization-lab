"""Audit four-factor interventions, including cross-study consistency."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/split_state_branches'


def key(bits):return 'control' if not any(bits) else ''.join(map(str,bits))


def contrasts(arms):
    out={}
    for size in range(1,5):
        for selected in itertools.combinations(range(4),size):
            groups={}
            for bits in itertools.product((0,1),repeat=4):
                fixed=tuple(bits[i] for i in range(4) if i not in selected)
                sign=(-1)**sum(1-bits[i] for i in selected)
                groups[fixed]=groups.get(fixed,0)+sign*arms[key(bits)]['comfort']
            out[''.join('GSPH'[i] for i in selected)]=st.mean(groups.values())
    return out


def audit(data,case,ph,original,previous):
    if data['status']!='complete_verified' or data['case']!=case or data['protocol_sha256']!=ph:raise ValueError('Wrong case identity')
    arms=data['arms']
    if set(arms)!=({'sham'}|{key(b) for b in itertools.product((0,1),repeat=4)}):raise ValueError('Missing factorial branch')
    control=arms['control']
    if control['rows']!=original:raise ValueError('Original continuation changed')
    if control['rows']!=arms['sham']['rows'] or control['fingerprints']!=arms['sham']['fingerprints']:raise ValueError('Sham differs')
    # Combined factors must reproduce the earlier three-factor study with
    # its boiler factor switched OFF, at every recorded scalar and fingerprint.
    for new,old in (('control','control'),('1100','100'),('0011','010'),('1111','110')):
        for field in ('rows','fingerprints'):
            if arms[new][field]!=previous['arms'][old][field]:raise ValueError('Cross-study combined-factor replay differs')
    for name,arm in arms.items():
        bits=(0,0,0,0) if name in ('control','sham') else tuple(map(int,name))
        if tuple(arm['bits'])!=bits or len(arm['rows'])!=48 or len(arm['fingerprints'])!=48:raise ValueError('Wrong bits/length')
        if arm['initial_boiler_K']!=data['recipient_boiler']:raise ValueError('Boiler initial state changed')
        if not bits[0] and arm['grid_change_max_K']!=0:raise ValueError('Unselected grid edited')
        if not bits[1] and arm['mass_change_max_K']!=0:raise ValueError('Unselected mass edited')
        if not bits[2] and arm['changed_pi_fields']:raise ValueError('Unselected PI edited')
        if not bits[3] and arm['changed_hold_fields']:raise ValueError('Unselected hold edited')
        for i,row in enumerate(arm['rows']):
            if not all(math.isfinite(x) for x in row) or not math.isclose(-row[1],sum(row[2:5]),rel_tol=1e-5,abs_tol=1e-10):raise ValueError('Reward closure/finite check failed')
            if (row[0],row[5])!=(original[i][0],original[i][5]):raise ValueError('Clock/occupancy changed')
        if not math.isclose(st.mean(x[2] for x in arm['rows'][24:]),arm['comfort'],abs_tol=1e-12,rel_tol=1e-12):raise ValueError('Morning mean differs')
        if not math.isclose(st.mean(-x[1] for x in arm['rows']),arm['loss'],abs_tol=1e-12,rel_tol=1e-12):raise ValueError('Total mean differs')
        if not bits[2] and not bits[3] and arm['fingerprints'][0]['action']!=control['fingerprints'][0]['action']:raise ValueError('Private-state leak into first action')
    pi_pairs=[]
    for g,s,h in itertools.product((0,1),repeat=3):
        a,b=(arms[key((g,s,p,h))] for p in (0,1))
        pi_pairs.append(dict(context=[g,s,h],exact_rows=a['rows']==b['rows'],exact_fingerprints=a['fingerprints']==b['fingerprints']))
    effects={}
    for name,bits in [('grid',(1,0,0,0)),('mass',(0,1,0,0)),('PI',(0,0,1,0)),('hold',(0,0,0,1)),('grid_mass',(1,1,0,0)),('all',(1,1,1,1))]:
        arm=arms[key(bits)]
        effects[name]=dict(comfort=arm['comfort'],absolute_delta=arm['comfort']-control['comfort'],
                          relative_change_percent=100*(arm['comfort']/control['comfort']-1),
                          activation={k:arm[k] for k in ('grid_change_max_K','mass_change_max_K','changed_pi_fields','changed_hold_fields')})
    return dict(case=case,control_comfort=control['comfort'],single_and_combined_changes=effects,
                factorial_comfort_contrasts=contrasts(arms),PI_toggle_exact_pairs=pi_pairs)


def main():
    path=OUT/'protocol.json';plan=json.loads(path.read_text());ph=hashlib.sha256(path.read_bytes()).hexdigest()
    if hashlib.sha256((REPO/'reports/scripts/branch_round2_split_states.py').read_bytes()).hexdigest()!=plan['source_sha256']:raise ValueError('Intervention source changed')
    cases=[]
    for case in plan['cases']:
        name=case['weather']+'__'+case['day']+'.json'
        d=json.loads((OUT/name).read_text())
        old=json.loads((OUT.parent/'state_branches'/name).read_text())
        with (ROOT/'results/training'/f'building_train_8__{case["weather"]}__V12.csv').open() as f:
            rows=[[float(x[k]) for k in ('epoch','reward','comfort','energy','carbon','occupancy')] for x in csv.DictReader(f)]
        cases.append(audit(d,case,ph,rows[case['warmup']:case['warmup']+48],old))
    result=dict(status='complete_verified',protocol_sha256=ph,cases=cases,
                scope=plan['scope'],factor_order='G air/wall grid, S slow mass, P inherited PI/demand/waterPI, H cooling hold',
                cross_study='All four combined-factor/control scalar and fingerprint continuations exactly match previous study with boiler factor OFF.')
    (OUT/'verified_review.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Four-factor split-state audit','','All68branches independently audited; each original/control/sham trace matches. Combined factors also exactly match the corresponding earlier three-factor branches.', '',
           '| Case | Type | Air/wall grid | Slow mass | PI | Hold |','|---|---|---:|---:|---:|---:|']
    for c in cases:
        e=c['single_and_combined_changes'];t=c['case']
        lines.append(f'| {t["weather"]}/{t["day"]} | {t["kind"]} | {e["grid"]["relative_change_percent"]:+.2f}% | {e["mass"]["relative_change_percent"]:+.2f}% | {e["PI"]["relative_change_percent"]:+.2f}% | {e["hold"]["relative_change_percent"]:+.2f}% |')
    lines += ['', 'Percent change in first-two-hour weighted comfort loss versus unchanged V12 in the SAME selected case, not a new Kaggle score. Full absolute effects and all interactions are in verified_review.json.', '',
      '## Interpretation','',
      'Phoenix: air/wall-grid replacement dominates the improvement (-55.27% on the failed date); replacing slow mass alone worsens comfort (+32.25%). The earlier combined thermal benefit should therefore not be called a thermal-mass recovery benefit. Hold replacement also worsens the failed (+12.50%) and nonfailed (+16.87%) morning. A blanket hold/PI reset is contradicted here.', '',
      'Denver failed morning: air/wall (-13.56%), mass (-12.64%) and hold (-20.26%) separately improve comfort. Both thermal factors + hold reproduce the earlier combined improvement (-42.06%). On Denver nonfailed control, air/wall and mass each worsen the small original loss by roughly98%; combined +239.61%. Report absolute as well as relative changes because the control baseline is small.', '',
      'PI toggle: compare every pair with the other three bits fixed. No claim of general PI irrelevance: all these branches start outside the PI window, zone integrals are already cleared, and changing a carried zone-demand cache may be ignored/overwritten before occupied feedback. Activation metadata must accompany null effects.', '',
      'G is the complete air/wall grid, not room air alone. This partial-transplant design retains V12 projection/observation/actuator history. Boiler state is fixed initially but may respond differently after intervention. Conditional branch effects are not physically realizable actions or complete causal mediation.', '',
      '## Actionable next hypothesis, not yet validated','',
      'Prioritize correcting the held SAT/pressure/airflow commands from public room observations, with spatial protection near occupancy. Avoid increasing PI gains or using average building/mass temperature as the sole guard. First measure the actual delivered per-zone flow and comfort-band side, then predeclare a bounded hold-refresh or allocation-veto test with the two nonfailed dates protected. Do not implement a per-scenario/date rule based on this retrospective analysis.', '',
      'No new policy or notebook from this analysis. The next candidate must be an actuator-feasible controller using public inputs, then validated on all training and a newly locked dev cohort. Round One paper and all old data remain unchanged.']
    (OUT/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('FOUR_FACTOR_REVIEW_VERIFIED',len(cases),'cases',68,'branches')
    print('PI_EXACT_ROW_PAIRS',sum(p['exact_rows'] for c in cases for p in c['PI_toggle_exact_pairs']),'/32')
    print('PI_EXACT_FINGERPRINT_PAIRS',sum(p['exact_fingerprints'] for c in cases for p in c['PI_toggle_exact_pairs']),'/32')


if __name__=='__main__':main()

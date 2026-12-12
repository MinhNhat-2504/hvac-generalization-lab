"""Audit fixed-budget public-input held-command candidates; no export."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'experiments/round2/baselines_20261202_v2'
OUT=REPO/'experiments/round2/analysis/hot_room_flow'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan=json.loads((OUT/'protocol.json').read_text());ph=sha(OUT/'protocol.json')
    if sha(REPO/'reports/scripts/round2_hot_room_flow.py')!=plan['policy_sha256'] or sha(REPO/'reports/scripts/run_round2_hot_room_flow.py')!=plan['source_sha256']:raise ValueError('Locked source changed')
    cases=[]
    for case in plan['cases']:
        d=json.loads((OUT/(case['weather']+'__'+case['day']+'.json')).read_text())
        if d['case']!=case or d['protocol_sha256']!=ph or d['status']!='complete_verified':raise ValueError('Invalid case')
        arms=d['arms']
        if set(arms)!={'control','disabled','occupied_hot','prestart_hot'}:raise ValueError('Missing arm')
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
        cases.append(dict(case=case,arms={k:{m:a[m] for m in ('comfort','loss','feedback_changes','feedback_vetoes')} for k,a in arms.items()}))
    gates={}
    for name in ('occupied_hot','prestart_hot'):
        failed=[c for c in cases if c['case']['kind']=='failed']
        gain=1-sum(c['arms'][name]['comfort'] for c in failed)/sum(c['arms']['control']['comfort'] for c in failed)
        morning_bad=[c['case']['weather']+'/'+c['case']['day'] for c in cases if c['arms'][name]['comfort']>c['arms']['control']['comfort']+max(1e-6,.001*abs(c['arms']['control']['comfort']))]
        loss_change=sum(c['arms'][name]['loss'] for c in cases)/sum(c['arms']['control']['loss'] for c in cases)-1
        changes=sum(c['arms'][name]['feedback_changes'] for c in cases)
        gates[name]=dict(failed_morning_mean_improvement=gain,morning_regressions=morning_bad,
                         mean_14h_loss_change=loss_change,changed_handler_steps=changes,
                         passed=bool(gain>=.05 and not morning_bad and loss_change<=.005 and changes>0))
    report=dict(status='complete_verified',scope=plan['scope'],cases=cases,gates=gates,
                notebook_exported=False,qualification='Exposed short development only; any pass requires new full training/dev qualification.')
    (OUT/'verified_review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(gates,indent=2))


if __name__=='__main__':main()

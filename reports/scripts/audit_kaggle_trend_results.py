"""Reconcile failed Kaggle screen privately without changing its frozen runner."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
import sys
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
import numpy as np
REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO),str(REPO/'reports/scripts')]
import run_kaggle_trend as r
from hvaclab.offhours_hold_worker import MorningAccumulator
from run_paper_robustness import morning_compare

def sha(data):return hashlib.sha256(data).hexdigest()

def reconcile(a,b):
    if isinstance(a,dict):
        if set(a)!=set(b):raise ValueError('derived keys differ')
        for k in a:reconcile(a[k],b[k])
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        if not math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-10):raise ValueError('derived value differs')
    elif a!=b:raise ValueError('derived metadata differs')

def audit(bundle):
    digest=sha(bundle.read_bytes());prefix='experiments/runs/kaggle_trend_20261110/'
    dest=REPO/'experiments/analysis/kaggle_trend_return'/digest[:12]
    with zipfile.ZipFile(bundle) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'))
        if m['status']!='private_kaggle_trend_return' or m['run_status']!='complete_no_candidate':raise ValueError('this audit expects completed failed screen')
        if len(names)!=len(set(names)) or set(names)!=set(m['files_sha256'])|{'manifest.json'}:raise ValueError('unexpected ZIP inventory')
        if sum(i.file_size for i in z.infolist())>128*1024**2:raise ValueError('oversized bundle')
        p=json.loads(z.read(prefix+'protocol.json'))
        if p!=json.loads((r.ROOT/'protocol.json').read_text()):raise ValueError('local/remote scientific protocol differs')
        if sha(z.read(prefix+'protocol.json'))!=m['protocol_sha256']:raise ValueError('protocol hash differs')
        for n,h in {**p['source_sha256'],**p['preserved_frozen_sha256'],**p['input_sha256']}.items():
            if sha((REPO/n).read_bytes())!=h:raise ValueError('source/input differs '+n)
        if sha((REPO/p['baseline_path']).read_bytes())!=p['baseline_sha256']:raise ValueError('V10 baseline cache differs')
        allowed=set(p['source_sha256'])|{p['baseline_path']}
        for i in z.infolist():
            n=i.filename;q=PurePosixPath(n)
            if q.is_absolute() or '..' in q.parts or ':' in n or '\\' in n or str(q)!=n or stat.S_ISLNK(i.external_attr>>16):raise ValueError('unsafe ZIP path')
            if n!='manifest.json':
                if not(n.startswith(prefix) or n in allowed):raise ValueError('unexpected ZIP root')
                if sha(z.read(n))!=m['files_sha256'][n]:raise ValueError('payload hash differs '+n)
                if n in allowed and z.read(n)!=(REPO/n).read_bytes():raise ValueError('returned source/baseline differs')
        for n in names:
            target=dest/n
            if target.exists() and target.read_bytes()!=z.read(n):raise ValueError('preserve existing import')
        for n in names:
            target=dest/n
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
    root=dest/prefix;records={};steps=0
    expected=[r.task('integration','building_9002','singapore_2','control',48),r.task('integration','building_9002','singapore_2','trend_both_2',864)]
    expected += [r.task('screen',b,w,a,4032) for b,w in r.PAIRS for a in r.SETTINGS]
    if {x.name for x in (root/'jobs').glob('*.json')}!={r.task_key(t)+'.json' for t in expected}:raise ValueError('job grid differs')
    with patch.object(r,'ROOT',root):
        for t in expected:
            d=r.validate(t,r.read(r.result_path(t)));acc=MorningAccumulator('UTC',simulation_clock_naive=True)
            for row in d['rows']:
                acc.add(row[0],SimpleNamespace(total_occupancy=int(row[5]),agent_reward_value=row[1],normalized_productivity_regret=-row[2]/.6,normalized_energy_cost=row[3]/.2,normalized_carbon_emission=row[4]/.2))
            reconcile(acc.days,d['morning']);steps+=len(d['rows'])
            records[r.task_key(t)]=d
    def rec(b,w,a):return records[r.task_key(r.task('screen',b,w,a,4032))]
    references=[rec(b,w,'control')['means'] for b,w in r.PAIRS]
    ranking={a:r.gate([rec(b,w,a) for b,w in r.PAIRS],references,.02) for a in r.SETTINGS if a!='control'}
    reconcile(ranking,r.read(root/'screen_review.json')['ranking'])
    status=r.read(root/'status.json')
    if status['status']!='complete_no_candidate' or status['worker'] is not None or any(v['passed'] for v in ranking.values()):raise ValueError('terminal screen status differs')
    cases=[]
    for b,w in r.PAIRS:
        base=rec(b,w,'control')
        for a in r.SETTINGS:
            if a=='control':continue
            cand=rec(b,w,a)
            if [(x[0],x[5]) for x in base['rows']]!=[(x[0],x[5]) for x in cand['rows']]:raise ValueError('paired exposure differs')
            delta={k:cand['means'][k]-base['means'][k] for k in ('loss','comfort','energy','carbon')}
            cases.append(dict(building=b,weather=w,arm=a,loss_change_pct=100*delta['loss']/base['means']['loss'],component_absolute_delta=delta,morning=morning_compare(base['morning'],cand['morning']),changed_zone_steps=cand['changed_zone_steps']))
    result=dict(status='failed_kaggle_screen_locally_reconciled',zip_sha256=digest,payloads=len(m['files_sha256']),jobs=len(expected),retained_steps=steps,all_settings_failed=True,notebook_exported=False,ranking=ranking,cases=cases,scope='Four exposed development prefixes; neither full monthly training/dev nor Kaggle organizer evaluation. Scalar and source reconciliation is not a rerun of every action.')
    (dest/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (REPO/'experiments/analysis/kaggle_trend_return/latest.json').write_text(json.dumps(dict(audit=str((dest/'audit.json').relative_to(REPO)),zip_sha256=digest),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    print('CASE_DETAILS')
    for c in cases:print(c['building'],c['weather'],c['arm'],round(c['loss_change_pct'],4),c['component_absolute_delta'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);audit(p.parse_args().bundle)

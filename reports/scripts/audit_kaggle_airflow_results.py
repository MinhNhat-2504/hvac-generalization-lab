"""Reconcile qualified Kaggle airflow run privately without changing its frozen runner."""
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
import run_kaggle_airflow as r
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
    digest=sha(bundle.read_bytes());prefix='experiments/runs/kaggle_airflow_20261113/'
    dest=REPO/'experiments/analysis/kaggle_airflow_return'/digest[:12]
    with zipfile.ZipFile(bundle) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'))
        if m['status']!='private_kaggle_airflow_return' or m['run_status']!='complete_notebook_ready':raise ValueError('this audit expects qualified airflow run')
        if len(names)!=len(set(names)) or set(names)!=set(m['files_sha256'])|{'manifest.json'}:raise ValueError('unexpected ZIP inventory')
        if sum(i.file_size for i in z.infolist())>256*1024**2:raise ValueError('oversized bundle')
        p=json.loads(z.read(prefix+'protocol.json'))
        if p!=json.loads((r.ROOT/'protocol.json').read_text()):raise ValueError('local/remote scientific protocol differs')
        if sha(z.read(prefix+'protocol.json'))!=m['protocol_sha256']:raise ValueError('protocol hash differs')
        for n,h in {**p['source_sha256'],**p['preserved_frozen_sha256'],**p['input_sha256']}.items():
            if sha((REPO/n).read_bytes())!=h:raise ValueError('source/input differs '+n)
        if sha((REPO/p['baseline_path']).read_bytes())!=p['baseline_sha256']:raise ValueError('V10 baseline cache differs')
        allowed=set(p['source_sha256'])|{p['baseline_path']}
        output_prefix='experiments/submission/kaggle_projected_reserve20/'
        exported={output_prefix+n for n in ('submission.ipynb','submission_policy.py','manifest.json')}
        if not exported<=set(names):raise ValueError('missing qualified export')
        for i in z.infolist():
            n=i.filename;q=PurePosixPath(n)
            if q.is_absolute() or '..' in q.parts or ':' in n or '\\' in n or str(q)!=n or stat.S_ISLNK(i.external_attr>>16):raise ValueError('unsafe ZIP path')
            if n!='manifest.json':
                if not(n.startswith(prefix) or n in allowed or n in exported):raise ValueError('unexpected ZIP root')
                if sha(z.read(n))!=m['files_sha256'][n]:raise ValueError('payload hash differs '+n)
                if n in allowed and z.read(n)!=(REPO/n).read_bytes():raise ValueError('returned source/baseline differs')
        for n in names:
            target=dest/n
            if target.exists() and target.read_bytes()!=z.read(n):raise ValueError('preserve existing import')
        for n in names:
            target=dest/n
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
    root=dest/prefix;records={};steps=0
    selection=r.read(root/'selection.json');winner=selection['arm']
    if winner!='projected_reserve20':raise ValueError('unexpected exported arm; audit its output path explicitly')
    expected=[r.task('integration','building_9002','singapore_2',a,48 if a=='control' else 864) for a in r.SETTINGS]
    expected += [r.task('screen',b,w,a,4032) for b,w in r.PAIRS for a in r.SETTINGS]
    expected += [r.task('full',b['building'],b['weather'],a,8640) for b in p['baseline_rows'] for a in ('control',winner)]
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
    screen=r.read(root/'screen_review.json');reconcile(ranking,screen['ranking'])
    if selection['screen_review_sha256']!=sha((root/'screen_review.json').read_bytes()):raise ValueError('selection not bound to screen')
    eligible=[a for a in ranking if ranking[a]['passed']]
    if min(eligible,key=lambda a:(ranking[a]['loss'],a))!=winner:raise ValueError('wrong selected winner')
    status=r.read(root/'status.json')
    if status['status']!='complete_notebook_ready' or status.get('worker') or status.get('active'):raise ValueError('terminal state differs')
    cache={(x['building'],x['weather']):x for x in p['baseline_rows']}
    fullrecords={}
    morning={};fullcases=[]
    for (b,w),old in cache.items():
        control=records[r.task_key(r.task('full',b,w,'control',8640))]
        cand=records[r.task_key(r.task('full',b,w,winner,8640))]
        if [(x[0],x[5]) for x in control['rows']]!=[(x[0],x[5]) for x in cand['rows']]:raise ValueError('full exposure differs')
        if not math.isclose(control['means']['loss'],abs(old['mean_reward']),rel_tol=1e-9,abs_tol=1e-10):raise ValueError('V10 monthly cache not reproduced')
        expected_comfort=-.6*old['prod_regret']/8640
        if not math.isclose(control['means']['comfort'],expected_comfort,rel_tol=1e-8,abs_tol=1e-10):raise ValueError('V10 comfort cache not reproduced')
        fullrecords[b,w]=cand
        morning[b+'/'+w]=morning_compare(control['morning'],cand['morning'])
        delta={k:cand['means'][k]-control['means'][k] for k in ('loss','comfort','energy','carbon')}
        fullcases.append(dict(building=b,weather=w,loss_change_pct=100*delta['loss']/control['means']['loss'],component_absolute_delta=delta,morning=morning[b+'/'+w]))
    summaries={}
    for split in ('training','dev'):
        selected=[(b,w) for b,w in cache if b.startswith('building_train_')==(split=='training')]
        refs=[dict(loss=abs(cache[b,w]['mean_reward']),comfort=-.6*cache[b,w]['prod_regret']/8640) for b,w in selected]
        summaries[split]=r.gate([fullrecords[b,w] for b,w in selected],refs,.01)
    full_review=r.read(root/'full_review.json');reconcile(summaries,full_review['splits'])
    final=r.read(root/'final_review.json');reconcile(summaries,final['splits']);reconcile(morning,final['morning'])
    if not all(v['passed'] for v in summaries.values()):raise ValueError('monthly gate failed')
    if final['arm']!=winner or final['protocol_sha256']!=m['protocol_sha256'] or not final['notebook_exported'] or final['full_parity_steps']!=432000:raise ValueError('final binding differs')
    output=dest/output_prefix
    if sha((output/'submission.ipynb').read_bytes())!=final['notebook_sha256'] or sha((output/'submission_policy.py').read_bytes())!=final['source_sha256']:raise ValueError('export hash differs')
    source=r.standalone(winner,p)
    if (output/'submission_policy.py').read_text()!=source:raise ValueError('source not reconstructed from locked policy')
    from hvaclab.submission.experimental import notebook_template
    from hvaclab.submission.build import build_notebook
    notebook=r.read(output/'submission.ipynb')
    expected_notebook=build_notebook(source,'','','',template=notebook_template(source,'kaggle_'+winner))
    if notebook!=expected_notebook:raise ValueError('notebook differs from reconstructed inference wrapper')
    for cell in notebook['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'submission.ipynb','exec')
    reconcile(final,r.read(output/'manifest.json'))
    cases=[]
    for b,w in r.PAIRS:
        base=rec(b,w,'control')
        for a in r.SETTINGS:
            if a=='control':continue
            cand=rec(b,w,a)
            if [(x[0],x[5]) for x in base['rows']]!=[(x[0],x[5]) for x in cand['rows']]:raise ValueError('paired exposure differs')
            delta={k:cand['means'][k]-base['means'][k] for k in ('loss','comfort','energy','carbon')}
            cases.append(dict(building=b,weather=w,arm=a,loss_change_pct=100*delta['loss']/base['means']['loss'],component_absolute_delta=delta,morning=morning_compare(base['morning'],cand['morning']),changed_action_steps=cand['changed_action_steps']))
    result=dict(status='qualified_kaggle_airflow_locally_reconciled',zip_sha256=digest,payloads=len(m['files_sha256']),jobs=len(expected),retained_steps=steps,notebook_exported=True,winner=winner,ranking=ranking,splits=summaries,cases=cases,full_cases=fullcases,morning_regressions=sum(len(x['failed']) for x in morning.values()),paired_mornings=sum(x['days'] for x in morning.values()),notebook_sha256=final['notebook_sha256'],source_sha256=final['source_sha256'],scope='Local engineering qualification only; no organizer score or generalization guarantee.')
    (dest/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (REPO/'experiments/analysis/kaggle_airflow_return/latest.json').write_text(json.dumps(dict(audit=str((dest/'audit.json').relative_to(REPO)),zip_sha256=digest),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','full_cases')},indent=2))
    promoted=REPO/output_prefix
    promoted.mkdir(parents=True,exist_ok=True)
    for n in ('submission.ipynb','submission_policy.py','manifest.json'):
        target=promoted/n;data=(output/n).read_bytes()
        if target.exists() and target.read_bytes()!=data:raise ValueError('preserve differing local export')
        if not target.exists():target.write_bytes(data)
    print('LOCALLY_AUDITED_NOTEBOOK',promoted/'submission.ipynb')
    print('CASE_DETAILS')
    for c in cases:print(c['building'],c['weather'],c['arm'],round(c['loss_change_pct'],4),c['component_absolute_delta'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);audit(p.parse_args().bundle)

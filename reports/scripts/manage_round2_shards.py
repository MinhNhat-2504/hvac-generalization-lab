"""Explicit approval per upload; read-only status/collection commands."""
import argparse,csv,json,subprocess
from pathlib import Path
import numpy as np
import energy_campaign_worker as b
from round2_delivery import OUT
from review_round2_training import mornings,compare
def cli(*args):return subprocess.run(['kaggle',*args],capture_output=True,text=True,encoding='utf-8',errors='replace')
def upload(index,approval):
    plan=b.read(OUT/'shard_plan.json');shard=plan['shards'][index];receipt=b.read(approval)
    assert receipt['approved_by_user'] is True and receipt['kernel']==shard['kernel'] and receipt['notebook_sha256']==shard['notebook_sha256']
    path=b.REPO/shard['folder'];assert b.sha(path/'evaluation.ipynb')==shard['notebook_sha256']
    meta=b.read(path/'kernel-metadata.json');assert meta['is_private'] and not meta['enable_gpu']
    assert not (path/'upload_receipt.json').exists(),'Inspect existing remote version before re-upload'
    active=0
    for other in plan['shards']:
        if not (b.REPO/other['folder']/'upload_receipt.json').exists():continue
        status=cli('kernels','status',other['kernel']);assert status.returncode==0,'Cannot verify remote resource use'
        value=(status.stdout+status.stderr).upper()
        if 'RUNNING' in value or 'QUEUED' in value:active+=1
        else:assert any(k in value for k in ('COMPLETE','ERROR','CANCEL')),'Unknown remote status'
    assert active<plan['max_concurrent_notebooks'],'Notebook concurrency cap reached'
    q=cli('kernels','push','-p',str(path));b.write(path/'upload_receipt.json',dict(returncode=q.returncode,output=q.stdout+q.stderr,approval_sha256=b.sha(approval)));print(q.stdout+q.stderr)
def collect():
    plan=b.read(OUT/'shard_plan.json');cases=[];missing=[]
    for s in plan['shards']:
        dest=OUT/'downloads'/str(s['index']);dest.mkdir(parents=True,exist_ok=True)
        # Download only trace/result/log artifacts, never the full environment.
        if (b.REPO/s['folder']/'upload_receipt.json').exists():
            q=cli('kernels','output',s['kernel'],'-p',str(dest),'--file-pattern',r'.*(shard_result\.json|__.*\.(csv|json|log))$')
            if q.returncode:missing.append(dict(shard=s['index'],error=q.stdout+q.stderr));continue
        receipts=list(dest.rglob('shard_result.json'))
        if len(receipts)!=1:
            missing.append(dict(shard=s['index'],reason='missing or duplicate shard completion receipt'));continue
        receipt=b.read(receipts[0]);assert len(receipt['smoke'])==len(receipt['full'])==5 and all(x['returncode']==0 for x in receipt['smoke']+receipt['full'])
        for label,arm,steps in [('smoke','V12',48),('full','combined',8640)]:
            assert {tuple(x['task']) for x in receipt[label]}=={(c['building'],c['weather'],arm,steps) for c in s['cases']}
        for c in s['cases']:
            name=c['building']+'__'+c['weather']+'__combined__8640'
            paths=list(dest.rglob(name+'.json'))
            if len(paths)!=1:missing.append(dict(case=c,reason='missing or duplicate result'));continue
            p=paths[0];d=b.read(p);trace=p.with_suffix('.csv');assert d['steps']==8640 and d['arm']=='combined' and d['model_sha256']==plan['model_sha256'] and b.sha(trace)==d['trace_sha256']
            with trace.open() as f:rows=list(csv.DictReader(f))
            refpath=b.ROOT/'results/training'/(c['building']+'__'+c['weather']+'__V12.csv')
            with refpath.open() as f:ref=list(csv.DictReader(f))
            assert len(rows)==len(ref)==8640
            for i,(x,y) in enumerate(zip(rows,ref)):
                assert int(x['step'])==i and all(np.isfinite(float(v)) for v in x.values())
                assert np.isclose(float(x['reward'])+sum(float(x[k]) for k in ('comfort','energy','carbon')),0,atol=1e-7)
                assert float(x['occupancy'])==float(y['occupancy']);x['epoch']=y['epoch']
            morning=compare(mornings(ref,d['naive_clock'],d['timezone']),mornings(rows,d['naive_clock'],d['timezone']))
            cases.append(dict(case=c,loss=float(-np.mean([float(x['reward']) for x in rows])),baseline_loss=float(-np.mean([float(x['reward']) for x in ref])),comfort=float(np.mean([float(x['comfort']) for x in rows])),baseline_comfort=float(np.mean([float(x['comfort']) for x in ref])),morning_failures=sum(x['failed'] for x in morning),morning_details=morning,seconds=d['seconds'],slack_counts=d['slack_counts']))
    report=dict(status='complete_verified' if len(cases)==30 and not missing else 'incomplete',cases=cases,missing=missing)
    if report['status']=='complete_verified':report['loss_change_percent']=100*(np.mean([x['loss'] for x in cases])/np.mean([x['baseline_loss'] for x in cases])-1)
    b.write(OUT/'collection.json',report);print(report['status'],len(cases),'/30')
def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('command',choices=['status','collect','upload']);p.add_argument('--index',type=int);p.add_argument('--approval');p.add_argument('--root');a=p.parse_args()
    if a.root:OUT=Path(a.root).resolve();assert OUT.is_relative_to(b.REPO)
    if a.command=='upload':assert a.index is not None and a.approval;upload(a.index,a.approval)
    elif a.command=='collect':collect()
    else:
        for s in b.read(OUT/'shard_plan.json')['shards']:
            if (b.REPO/s['folder']/'upload_receipt.json').exists():print(s['kernel'],cli('kernels','status',s['kernel']).stdout)
            else:print(s['kernel'],'NOT_UPLOADED')
if __name__=='__main__':main()

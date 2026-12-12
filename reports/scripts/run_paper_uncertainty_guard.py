"""Fixed 16-job development screen; no fresh cohort or notebook promotion."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'reports/scripts')]
import run_paper_dynamic_study as old
from run_paper_dynamic_study import sha, read, write, immutable, check_hashes, score_row
from paper_full_mechanism import make_controller
from paper_uncertainty_guard import UncertaintyGuard
RUN = REPO/'experiments/runs/paper_uncertainty_guard_20261110'
CONTRACT = REPO/'reports/paper_submission/generated/uncertainty_guard/contract.json'
ARMS = ('full', 'threshold', 'uncertainty')

def key(t):
    return '__'.join(str(t[k]) for k in ('kind','building','weather','arm'))

def path(t):
    return RUN/'jobs'/(key(t)+'.result.json')

def locked():
    p = read(CONTRACT)
    check_hashes(p['frozen_sha256'])
    check_hashes(p['sources_sha256'])
    check_hashes(p['input_sha256'])
    RUN.mkdir(parents=True, exist_ok=True)
    immutable(RUN/'protocol.json', p)
    return p

def validate(t, result):
    previous = old.RUN
    old.RUN = RUN
    try:
        old.validate(t, result)
    finally:
        old.RUN = previous
    if t['arm'] == 'disabled' and result['parity_steps'] != t['steps']:
        raise ValueError('full/disabled parity incomplete')
    if t['kind'] == 'smoke' and t['arm'] == 'uncertainty' and result['telemetry'].get('searches',0) <= 0:
        raise ValueError('uncertainty smoke never compared forecast candidates')
    return result

def job(index):
    p = locked()
    t = p['tasks'][index]
    if path(t).exists():
        validate(t, read(path(t)))
        return
    from smart_buildings import evaluate as ev
    from hvaclab.offhours_hold_worker import MorningAccumulator
    from paper_robustness_tools import tail_metrics
    folder = REPO/'smart_buildings/holdout_scenarios/dev'/t['building']/t['weather']
    env = ev.load_hybrid_environment(folder/'config.gin')
    meta = ev.create_building_meta_data(env, folder)
    spec = env.action_spec()
    base = make_controller(meta, spec, p['v10_parameters'], 'full')
    policy = base if t['arm'] == 'full' else UncertaintyGuard(base, t['arm'])
    shadow = make_controller(meta, spec, p['v10_parameters'], 'full') if t['arm'] == 'disabled' else None
    obs, _ = env.reset()
    epoch = env.current_simulation_timestamp.value/1e9
    morning = MorningAccumulator(meta['time_zone'], simulation_clock_naive=env.current_simulation_timestamp.tz is None)
    rows = []
    decisions = []
    started = time.monotonic()
    for i in range(t['steps']):
        action = ev.validate_action(policy.get_action(obs), spec)
        if shadow is not None:
            other = ev.validate_action(shadow.get_action(obs), spec)
            if any(not np.array_equal(action[k], other[k]) for k in action):
                raise ValueError('disabled guard differs from full')
        if isinstance(policy, UncertaintyGuard):
            decisions.append(dict(step=i, **policy.last_decision))
        obs, reward, end, trunc, _ = env.step(action)
        row, response = score_row(env, reward)
        if row[0] != epoch+(i+1)*300:
            raise ValueError('clock differs')
        rows.append(row)
        morning.add(row[0], response)
        if (end or trunc) and i+1 < t['steps']:
            raise ValueError('short rollout')
        if (i+1)%288 == 0:
            print('HEARTBEAT',i+1,'/',t['steps'],flush=True)
    occupied = [r[2] for r in rows if r[5]]
    result = dict(status='complete_verified', task=t, protocol_sha256=sha(RUN/'protocol.json'),
                  rows=rows, morning=morning.days, tail=tail_metrics(occupied) if occupied else None,
                  means={k:float(np.mean([-r[1] if k=='loss' else r[j] for r in rows])) for k,j in (('loss',1),('comfort',2),('energy',3),('carbon',4))},
                  telemetry=policy.report() if isinstance(policy,UncertaintyGuard) else {},
                  decisions=decisions, parity_steps=t['steps'] if shadow is not None else 0,
                  seconds=time.monotonic()-started)
    validate(t, result)
    write(path(t), result)
    print('GUARD_JOB_VERIFIED',index,key(t),flush=True)

def schedule(indices, workers, min_free):
    import psutil
    pending = []
    active = []
    p = locked()
    all_tasks = p['tasks']
    for i in indices:
        if path(all_tasks[i]).exists():
            validate(all_tasks[i], read(path(all_tasks[i])))
        else:
            pending.append(i)
    try:
        while pending or active:
            for item in list(active):
                code = item['proc'].poll()
                if code is None:
                    continue
                item['log'].close()
                active.remove(item)
                if code:
                    raise RuntimeError('worker failed; inspect job '+str(item['index']))
                validate(all_tasks[item['index']], read(path(all_tasks[item['index']])))
            while pending and len(active)<workers and psutil.virtual_memory().available >= min_free*2**30:
                i = pending.pop(0)
                log = (RUN/'jobs'/(key(all_tasks[i])+'.log')).open('a',encoding='utf-8')
                proc = subprocess.Popen([sys.executable,'-u',__file__,'job','--index',str(i)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                active.append(dict(index=i,proc=proc,log=log,created=psutil.Process(proc.pid).create_time()))
            completed = sum(path(t).exists() for t in all_tasks)
            write(RUN/'status.json',dict(status='running',completed=completed,total=len(all_tasks),
                  active=[dict(index=x['index'],pid=x['proc'].pid,created=x['created']) for x in active],
                  available_gib=psutil.virtual_memory().available/2**30,updated_at=time.time()))
            time.sleep(3)
    except BaseException as error:
        for item in active:
            if item['proc'].poll() is None:
                item['proc'].terminate()
            item['proc'].wait()
            item['log'].close()
        write(RUN/'status.json',dict(status='failed',error=repr(error),active=[],completed=sum(path(t).exists() for t in all_tasks),total=len(all_tasks)))
        raise

def review():
    from run_paper_robustness import morning_compare
    p = locked()
    records = {}
    for t in p['tasks']:
        d = validate(t,read(path(t)))
        if t['kind'] == 'development':
            records[t['building'],t['weather'],t['arm']] = d
    comparisons = {}
    for candidate, reference in (('threshold','full'),('uncertainty','full'),('uncertainty','threshold')):
        cases = []
        for b,w in p['cases']:
            a, c = records[b,w,reference], records[b,w,candidate]
            if [(x[0],x[5]) for x in a['rows']] != [(x[0],x[5]) for x in c['rows']]:
                raise ValueError('paired clock/occupancy differs')
            morning = morning_compare(a['morning'],c['morning'])
            delta = []
            for day in sorted(a['morning']):
                x,y = a['morning'][day], c['morning'][day]
                delta.append(-.6*y['prod_regret']/y['steps'] + .6*x['prod_regret']/x['steps'])
            cases.append(dict(building=b,weather=w,reference_means=a['means'],candidate_means=c['means'],
                              morning=morning,morning_deltas=delta,reference_tail=a['tail'],candidate_tail=c['tail']))
        deltas = [v for c in cases for v in c['morning_deltas']]
        mean_loss_a = float(np.mean([c['reference_means']['loss'] for c in cases]))
        mean_loss_b = float(np.mean([c['candidate_means']['loss'] for c in cases]))
        comparisons[candidate+'_vs_'+reference] = dict(cases=cases,
            loss_change_pct=100*(mean_loss_b/mean_loss_a-1),
            primary_mean_paired_morning_delta=float(np.mean(deltas)),
            positive_morning_excess_sum=float(sum(max(v,0) for v in deltas)),
            worst_morning_delta=max(deltas),morning_regressions=sum(len(c['morning']['failed']) for c in cases),
            mornings=len(deltas))
    result = dict(status='development_screen_complete_no_notebook',comparisons=comparisons,
                  protocol_sha256=sha(RUN/'protocol.json'),
                  scope=p['reporting'],new_efficacy_cohort=False,notebook_exported=False)
    write(RUN/'verified_review.json',result)
    print('GUARD_DEVELOPMENT_REVIEW_COMPLETE',flush=True)

def collect(output):
    review()
    files = [p for p in RUN.rglob('*') if p.is_file() and p.suffix in ('.json','.log')]+[CONTRACT]
    manifest = dict(status='uncertainty_guard_development_screen',new_efficacy=False,jobs=16,
                    contract_sha256=sha(CONTRACT),files_sha256={p.relative_to(REPO).as_posix():sha(p) for p in files})
    if output.exists():
        with zipfile.ZipFile(output) as z:
            if json.loads(z.read('manifest.json')) != manifest:
                raise ValueError('preserve different existing result ZIP')
            for n,h in manifest['files_sha256'].items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:
                    raise ValueError('existing bundle corrupted')
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p,p.relative_to(REPO).as_posix())
            z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        with zipfile.ZipFile(output) as z:
            for n,h in manifest['files_sha256'].items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:
                    raise ValueError('new bundle corrupted')
    print('GUARD_RESULTS_BUNDLE_VERIFIED',output,sha(output),flush=True)

def main():
    os.chdir(REPO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['plan','job','run','review','collect'])
    parser.add_argument('--index',type=int)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--min-free-gib',type=float,default=8)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not 1<=args.workers<=2 or args.min_free_gib<8:
        raise ValueError('outside resource budget')
    p = locked()
    (RUN/'jobs').mkdir(exist_ok=True)
    if args.stage=='plan':
        print('GUARD_PROTOCOL_VERIFIED',len(p['tasks']),'jobs',sha(CONTRACT),flush=True)
    elif args.stage=='job':
        if args.index is None or not 0<=args.index<len(p['tasks']):
            raise ValueError('unknown task index')
        job(args.index)
    elif args.stage=='run':
        from run_paper_lastmile import acquire_lock
        import psutil
        lock = acquire_lock(RUN/'scheduler.lock')
        try:
            if (RUN/'status.json').exists():
                for item in read(RUN/'status.json').get('active',[]):
                    try:
                        proc=psutil.Process(item['pid'])
                        if proc.create_time()==item['created'] and proc.status() not in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD):
                            raise RuntimeError('old guard worker remains alive')
                    except psutil.NoSuchProcess:
                        pass
            schedule(range(4),args.workers,args.min_free_gib)
            schedule(range(len(p['tasks'])),args.workers,args.min_free_gib)
            review()
            write(RUN/'status.json',dict(status='complete_verified',completed=16,total=16,active=[],updated_at=time.time()))
        finally:
            lock.close()
    elif args.stage=='review':
        review()
    else:
        if args.output is None:
            raise ValueError('output ZIP required')
        collect(args.output.resolve())

if __name__=='__main__':
    main()

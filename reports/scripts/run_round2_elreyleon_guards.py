"""Development stage for the locked elreyleon guard candidates (elreyleon_guards.py).

Dev cases: the 39 already-exposed new-building cases (27 transfer + 12 P5) on which unchanged elreyleon was run.
Arms: g_m1, g_m1_r1, g_m1_r2 (see elreyleon_guards.VARIANTS). Paired against frozen hot_loop_full and unchanged
elreyleon receipts (same simulator, same reset seed). Lean runner: identical environment loop to the release audit,
which reproduced the frozen elreyleon traces with reward diff 0.0; here an 'elreyleon_parity' check re-runs the
unchanged policy on one case and must match its frozen receipt mean loss to 1e-12.

Selection rule (locked before any candidate rollout): among arms whose worst case vs hot_loop_full is <= +3%,
pick the lowest pooled loss; if none qualifies, pick the lowest worst case. The selected arm is then confirmed on a
fresh, not-yet-generated cohort (separate protocol). These 39 dev results are not a confirmation.

Commands: lock | run [--workers N] | --task ARM CASE_INDEX | review
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import elreyleon_guards as guards
import run_round2_elreyleon_transfer as transfer

worker, benchmark, rescan = transfer.worker, transfer.benchmark, transfer.rescan
ROOT = worker.REPO / 'experiments/round2'
OUT = ROOT / 'elreyleon_guards_20261208'
SCRIPT = Path(__file__).resolve()
COHORTS = {
    'transfer27': dict(plan=ROOT / 'elreyleon_transfer_20261208/plan.json',
                       hot_loop=ROOT / 'hot_loop_transfer_20261207/hot_loop_full/jobs',
                       elreyleon=ROOT / 'elreyleon_transfer_20261208/elreyleon/jobs'),
    'p5': dict(plan=ROOT / 'elreyleon_p5_20261208/plan.json',
               hot_loop=ROOT / 'k4_p5_20261207/hot_loop_full/jobs',
               elreyleon=ROOT / 'elreyleon_p5_20261208/elreyleon/jobs'),
}
ARMS = list(guards.VARIANTS)
PARITY_ARM = 'elreyleon_parity'
RULE = ('Among arms with worst case vs hot_loop_full <= +3%, lowest pooled loss; else lowest worst case. '
        'Dev only; the selected arm must be confirmed on a fresh cohort under a separate locked protocol.')


def case_key(case):
    return f"{case['cohort']}__{case['building']}__{case['weather']}"


def receipt_name(case):
    return worker.key(dict(building=case['building'], weather=case['weather'], scenarios=case['scenarios'],
                           group='bench', arm='nb', steps=8640)) + '.json'


def lock():
    model = worker.read(transfer.OUT / 'plan.json')['models'][transfer.ARM]
    assert worker.sha(worker.REPO / model['path']) == model['sha256']
    cases, receipts = [], {}
    for cohort, src in COHORTS.items():
        for c in worker.read(src['plan'])['cases']:
            case = dict(cohort=cohort, building=c['building'], weather=c['weather'], scenarios=c['scenarios'])
            for arm in ('hot_loop', 'elreyleon'):
                path = src[arm] / receipt_name(case)
                r = worker.read(path)
                assert r['status'] == 'complete_verified' and r['steps'] == 8640
                receipts[path.relative_to(ROOT).as_posix()] = worker.sha(path)
            cases.append(case)
    assert len(cases) == 39, len(cases)
    plan = dict(model=model, arms={a: list(p) for a, p in guards.VARIANTS.items()}, cases=cases,
                parity_case=0, receipts=receipts, rule=RULE,
                constants={k: getattr(guards, k) for k in ('PRICE_TRIGGER_K', 'PRICE_UP', 'PRICE_DOWN', 'PRICE_CAP',
                                                           'RELEASE_CAP_K', 'CONFIRM_STEPS', 'CONFIRM_FRACTION')},
                sources={p.name: worker.sha(p) for p in (SCRIPT, Path(guards.__file__), Path(transfer.__file__),
                                                        Path(rescan.__file__))},
                reset_seed=20261202, steps=8640)
    path = OUT / 'plan.json'
    if path.exists():
        assert worker.read(path) == plan, 'locked plan or sources changed'
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        worker.write(path, plan)
    return plan


def run_task(arm, index, steps=8640):
    plan = worker.read(OUT / 'plan.json')
    case = plan['cases'][index]
    out = OUT / arm / (case_key(case) + ('.json' if steps == 8640 else f'.smoke{steps}.json'))
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    notebook = worker.REPO / plan['model']['path']
    assert worker.sha(notebook) == plan['model']['sha256']
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    base = rescan.load_policy(notebook)
    cls = base if arm == PARITY_ARM else guards.make(base, plan['arms'][arm])
    os.chdir(worker.ROOT)
    sys.path.insert(0, str(worker.ROOT))
    from smart_buildings import evaluate as ev
    from numba import njit

    @njit
    def seed_numba(seed):
        np.random.seed(seed)

    random.seed(20261202)
    np.random.seed(20261202)
    seed_numba(20261202)
    folder = worker.ROOT / case['scenarios'] / case['building'] / case['weather']
    env = ev.load_hybrid_environment(folder / 'config.gin')
    spec = env.action_spec()
    policy = cls(ev.create_building_meta_data(env, folder), spec)
    obs, _ = env.reset()
    sums = dict(loss=0.0, comfort=0.0, energy_carbon=0.0)
    start = time.time()
    for i in range(steps):
        action = policy.get_action(obs)
        valid = ev.validate_action(action, spec)
        obs, reward, done, truncated, _ = env.step(valid)
        assert not done and not truncated
        info, resp = env.get_reward_info_and_response()
        sums['loss'] -= float(reward)
        sums['comfort'] -= .6 * float(resp.normalized_productivity_regret)
        sums['energy_carbon'] += .2 * float(resp.normalized_energy_cost + resp.normalized_carbon_emission)
    stats = dict(getattr(policy, 'stats', {}))
    result = dict(status='complete_verified', arm=arm, case=case, steps=steps,
                  means={k: v / steps for k, v in sums.items()},
                  guarded_steps=int(stats.get('guarded_steps', 0)),
                  controller_errors=int(getattr(policy, 'controller_errors', 0)),
                  guard_stats=dict(getattr(policy, 'guard_stats', {})),
                  sanitizer_fixes=dict(getattr(getattr(policy, '_sanitize', None), 'fixes', {})),
                  seconds=time.time() - start, plan_sha256=worker.sha(OUT / 'plan.json'))
    assert result['guarded_steps'] == 0 and result['controller_errors'] == 0, result
    worker.write(out, result)


def tasks(plan):
    items = [(PARITY_ARM, plan['parity_case'])]
    items += [(arm, i) for i in range(len(plan['cases'])) for arm in plan['arms']]
    return items


def run(workers):
    plan = lock()
    items = tasks(plan)
    active, done = [], set()
    status = OUT / 'status.json'
    while len(done) < len(items):
        for item in active[:]:
            code = item['p'].poll()
            if code is None:
                continue
            item['log'].close()
            active.remove(item)
            if code:
                worker.write(status, dict(status='failed', task=items[item['i']], returncode=code))
                for x in active:
                    x['p'].wait()
                raise RuntimeError(f'task failed {items[item["i"]]}')
            done.add(item['i'])
        for i, (arm, index) in enumerate(items):
            if i in done or any(x['i'] == i for x in active):
                continue
            if (OUT / arm / (case_key(plan['cases'][index]) + '.json')).exists():
                done.add(i)
                continue
            if len(active) >= workers:
                break
            logdir = OUT / 'logs'
            logdir.mkdir(parents=True, exist_ok=True)
            log = (logdir / f'{arm}__{index}.log').open('a')
            p = subprocess.Popen(['unshare', '-rn', sys.executable, '-u', str(SCRIPT), '--task', arm, str(index)],
                                 stdout=log, stderr=subprocess.STDOUT)
            active.append(dict(i=i, p=p, log=log))
        worker.write(status, dict(status='running', completed=len(done), total=len(items), updated_at=time.time()))
        if len(done) < len(items):
            time.sleep(10)
    worker.write(status, dict(status='complete_verified', completed=len(done), total=len(items), updated_at=time.time()))
    review()


def review():
    plan = worker.read(OUT / 'plan.json')
    base = {}
    for case in plan['cases']:
        src = COHORTS[case['cohort']]
        h = worker.read(src['hot_loop'] / receipt_name(case))['means']
        e = worker.read(src['elreyleon'] / receipt_name(case))['means']
        base[case_key(case)] = (h, e)
    parity = None
    pfile = OUT / PARITY_ARM / (case_key(plan['cases'][plan['parity_case']]) + '.json')
    if pfile.exists():
        got = worker.read(pfile)['means']['loss']
        want = base[case_key(plan['cases'][plan['parity_case']])][1]['loss']
        parity = dict(got=got, frozen=want, abs_diff=abs(got - want), passed=abs(got - want) <= 1e-12)
    arms = {}
    for arm in plan['arms']:
        rows = []
        for case in plan['cases']:
            f = OUT / arm / (case_key(case) + '.json')
            if not f.exists():
                continue
            r = worker.read(f)
            h, e = base[case_key(case)]
            rows.append(dict(cohort=case['cohort'], building=case['building'], weather=case['weather'],
                             loss=r['means']['loss'], comfort=r['means']['comfort'],
                             hot_loop=h['loss'], elreyleon=e['loss'],
                             change_vs_hot_loop_pct=100 * (r['means']['loss'] / h['loss'] - 1),
                             change_vs_elreyleon_pct=100 * (r['means']['loss'] / e['loss'] - 1),
                             guard_stats=r['guard_stats']))
        if not rows:
            continue
        tot = lambda f, g=rows: sum(x[f] for x in g)
        worst = max(rows, key=lambda x: x['change_vs_hot_loop_pct'])
        arms[arm] = dict(completed=len(rows), total=len(plan['cases']),
                         pooled_vs_hot_loop_pct=100 * (tot('loss') / tot('hot_loop') - 1),
                         pooled_vs_elreyleon_pct=100 * (tot('loss') / tot('elreyleon') - 1),
                         worst=worst, cases_worse_than_3pct=sum(x['change_vs_hot_loop_pct'] > 3 for x in rows),
                         by_cohort={c: 100 * (tot('loss', g) / tot('hot_loop', g) - 1)
                                    for c in COHORTS for g in [[x for x in rows if x['cohort'] == c]] if g},
                         cases=rows)
    complete = arms and all(a['completed'] == a['total'] for a in arms.values()) and len(arms) == len(plan['arms'])
    selected = None
    if complete:
        ok = [a for a in arms if arms[a]['worst']['change_vs_hot_loop_pct'] <= 3]
        selected = (min(ok, key=lambda a: arms[a]['pooled_vs_hot_loop_pct']) if ok
                    else min(arms, key=lambda a: arms[a]['worst']['change_vs_hot_loop_pct']))
    eh = [base[k] for k in base]
    out = dict(status='complete' if complete else 'partial', rule=plan['rule'], parity=parity, selected=selected,
               elreyleon_pooled_vs_hot_loop_pct=100 * (sum(e['loss'] for _, e in eh) / sum(h['loss'] for h, _ in eh) - 1),
               arms=arms)
    worker.write(OUT / 'review.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'arms'}, indent=1))
    for a, v in arms.items():
        print(a, {k: (round(v[k], 3) if isinstance(v[k], float) else v[k]) for k in
                  ('completed', 'pooled_vs_hot_loop_pct', 'pooled_vs_elreyleon_pct', 'cases_worse_than_3pct')},
              'worst', v['worst']['building'], v['worst']['weather'], round(v['worst']['change_vs_hot_loop_pct'], 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', choices=('lock', 'run', 'review', 'smoke'))
    parser.add_argument('--task', nargs=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=8640)
    args = parser.parse_args()
    if args.task:
        run_task(args.task[0], int(args.task[1]), args.steps)
    elif args.command == 'lock':
        lock()
    elif args.command == 'run':
        run(args.workers)
    elif args.command == 'review':
        review()


if __name__ == '__main__':
    main()

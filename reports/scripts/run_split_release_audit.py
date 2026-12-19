"""False-release audit of the unchanged public OptSplitV4 notebook (third controller of the release audit).

Measurement only: nothing is tuned or selected from these results.

Cases: the 49 Gate / Transfer / P5 cases of the elreyleon release audit (release_ablation_20261209 plan, p6 excluded).
Released zone-step (same definition as the elreyleon audit): during a scheduled-comfort step, a zone whose target band,
as returned by the controller's own _targets BEFORE its end-of-shift skip (_apply_eos), lies outside the comfort
window (low < comfort_low or high > comfort_high). End-of-shift idle steps are counted separately (eos_*), not as release.
A released zone-step is false if the simulator zone's average occupancy after the step is > 0.
Parity: P5 cases must reproduce the OptSplitV4 loss of split_benchmark_20261219 (same model, seed, config).
Workers run network-isolated in WSL (unshare -rn, python -I), like run_split_offline.py.

Commands: lock | worker INDEX [SMOKE_STEPS] | run [--workers N] | review
"""
import hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
D = ROOT / 'experiments/round2'
SIM = D / 'baselines_20261202_v2'
OUT = D / 'split_release_audit_20261220'
LOCK = OUT / 'plan.json'
BENCH = D / 'split_benchmark_20261219'
MODEL = D / 'lb_research_20261219/optsplit/smart-buildings-optsplitv4-public-exact-0-00916.ipynb'
PY = os.environ.get('HVAC_WSL_PYTHON', '/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python')  # Linux venv path inside WSL
SEED = 20261202
EPS = 1e-6


def read(f):
    return json.loads(Path(f).read_text(encoding='utf8'))


def save(f, obj):
    t = Path(f).with_suffix('.tmp')
    t.write_text(json.dumps(obj, indent=1, allow_nan=False), encoding='utf8')
    t.replace(f)


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def key(c):
    return c['building'] + '__' + c['weather']


def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [c for c in read(D / 'release_ablation_20261209/plan.json')['cases'] if c['cohort'] != 'p6']
    assert len(cases) == 49
    files = {}
    for f in (SCRIPT, SCRIPT.with_name('run_public_benchmark.py'), SCRIPT.with_name('run_split_offline.py'), SIM / 'manifest.json', MODEL, BENCH / 'plan_v2.json'):
        files[f.relative_to(ROOT).as_posix()] = sha(f)
    for c in cases:
        g = SIM / c['scenarios'] / c['building'] / c['weather'] / 'config.gin'
        files[g.relative_to(ROOT).as_posix()] = sha(g)
    plan = dict(cases=cases, files=files, seed=SEED, steps=8640,
                rule='Measurement only. No arm is selected or tuned from these results. Locked before any audit rollout.')
    if LOCK.exists():
        assert read(LOCK) == plan, 'plan changed'
    else:
        save(LOCK, plan)
    return plan


def receipt(i):
    return OUT / f'case_{i:02}.json'


def bench_loss(c):
    """OptSplitV4 loss for this case from the locked split benchmark, if it exists."""
    p = read(BENCH / 'plan_v2.json')
    for i, (name, k) in enumerate(p['jobs']):
        if name == 'optsplit' and k == key(c) and (BENCH / f'job_{i:02}_8640.json').exists():
            return read(BENCH / f'job_{i:02}_8640.json')['loss']
    return None


def worker(i, smoke=None):
    assert sys.platform == 'linux' and os.getuid() == 0
    import socket
    assert socket.if_nameindex() == [(1, 'lo')]
    sys.path.insert(0, str(SCRIPT.parent))
    import run_public_benchmark as bench
    import numpy as np
    from numba import njit
    plan = read(LOCK)
    for path, h in plan['files'].items():
        assert sha(ROOT / path) == h, path
    c = plan['cases'][i]
    folder = SIM / c['scenarios'] / c['building'] / c['weather']
    os.chdir(SIM)
    sys.path.insert(0, str(SIM))
    from smart_buildings import evaluate as ev

    @njit
    def seed(x):
        np.random.seed(x)

    bench.STUB = BENCH / 'stub'
    bench.ensure_stub()
    cls = bench.load_notebook_policy(MODEL)
    random.seed(SEED); np.random.seed(SEED); seed(SEED)
    env = ev.load_hybrid_environment(folder / 'config.gin')
    spec = env.action_spec()
    ctrl = cls(ev.create_building_meta_data(env, folder), spec)
    zone_of = {device: z.zone_id for z in env.building.zones for device in z.devices}

    def patch(inner):
        for k in type(inner).__mro__:
            if '_apply_eos' in k.__dict__ and not getattr(k, '_audit_patched', False):
                orig = k.__dict__['_apply_eos']

                def wrapped(self, low, high, now, engaged, hour, _orig=orig):
                    out = _orig(self, low, high, now, engaged, hour)
                    self._audit = (np.array(low, float), np.array(high, float), bool(now), out[3] is False and engaged)
                    return out
                k._apply_eos = wrapped
                k._audit_patched = True

    obs, _ = env.reset()
    sums = np.zeros(3)
    tot = dict(occupied_zone_steps=0, comfort_zone_steps=0, released_steps=0, false_release_steps=0,
               false_release_people_steps=0.0, false_release_comfort_k=0.0, max_false_gap_k=0.0,
               eos_steps=0, eos_occupied_zone_steps=0)
    events, open_ev, routes = [], {}, {}
    steps = smoke or plan['steps']
    for t in range(steps):
        inner = getattr(ctrl, '_inner', None)
        if inner is not None:
            patch(inner); inner._audit = None
        act = ctrl.get_action(obs)
        inner = ctrl._inner
        patch(inner)
        a = getattr(inner, '_audit', None)
        routes[str(ctrl.chosen)] = routes.get(str(ctrl.chosen), 0) + 1
        obs, reward, done, truncated, _ = env.step(ev.validate_action(act, spec))
        assert not done and not truncated
        info, r = env.get_reward_info_and_response()
        sums += [-float(reward), -.6 * float(r.normalized_productivity_regret),
                 .2 * (float(r.normalized_energy_cost) + float(r.normalized_carbon_emission))]
        if a is None or not a[2]:
            for j in list(open_ev):
                events.append(open_ev.pop(j))
            continue
        low, high, _, eos = a
        lo_c, hi_c = inner.comfort
        rel = (low < lo_c - EPS) | (high > hi_c + EPS)
        if eos:
            tot['eos_steps'] += 1
        for j, zone in enumerate(inner.zones):
            z = info.zone_reward_infos[zone_of[zone]]
            people = float(z.average_occupancy)
            tot['comfort_zone_steps'] += 1
            tot['occupied_zone_steps'] += people > 0
            if eos:
                tot['eos_occupied_zone_steps'] += people > 0
            if not rel[j]:
                if j in open_ev:
                    events.append(open_ev.pop(j))
                continue
            tot['released_steps'] += 1
            if people > 0:
                gap = max(0.0, z.zone_air_temperature - z.cooling_setpoint_temperature,
                          z.heating_setpoint_temperature - z.zone_air_temperature)
                tot['false_release_steps'] += 1
                tot['false_release_people_steps'] += people
                tot['false_release_comfort_k'] += gap * people
                tot['max_false_gap_k'] = max(tot['max_false_gap_k'], gap)
                e = open_ev.setdefault(j, dict(zone=zone, start_step=t, steps=0, max_gap_k=0.0, people=people,
                                               route=str(ctrl.chosen)))
                e['steps'] += 1
                e['max_gap_k'] = max(e['max_gap_k'], gap)
            elif j in open_ev:
                events.append(open_ev.pop(j))
    events.extend(open_ev.values())
    loss, comfort, energy = sums / steps
    ref = None if smoke else bench_loss(c)
    if not smoke and c['cohort'] == 'p5':
        assert ref is not None, 'P5 parity reference missing'
    parity = None if ref is None else abs(loss - ref)
    if ref is not None:
        assert parity <= 1e-9 + 1e-6 * abs(ref), ('parity', loss, ref)
    save(OUT / f'smoke_{i:02}_{smoke}.json' if smoke else receipt(i), dict(status='complete_verified', case=c, plan=sha(LOCK), means=dict(loss=loss, comfort=comfort, energy_carbon=energy),
                          parity_abs_diff=parity, audit=tot, events=events, routes=routes))


def review():
    plan = read(LOCK)
    by = {}
    for i, c in enumerate(plan['cases']):
        if not receipt(i).exists():
            continue
        r = read(receipt(i))
        assert r['plan'] == sha(LOCK)
        g = by.setdefault(c['cohort'], dict(n=0, released=0, false=0, people_steps=0.0, max_gap_k=0.0, events=0, parity_checked=0))
        g['n'] += 1; g['released'] += r['audit']['released_steps']; g['false'] += r['audit']['false_release_steps']
        g['people_steps'] += r['audit']['false_release_people_steps']; g['events'] += len(r['events'])
        g['max_gap_k'] = max(g['max_gap_k'], r['audit']['max_false_gap_k']); g['parity_checked'] += r['parity_abs_diff'] is not None
    for g in by.values():
        g['rate_pct'] = 100 * g['false'] / max(g['released'], 1)
    save(OUT / 'review.json', by)
    return by


def run(workers):
    import psutil
    plan = lock()
    # Gate/Transfer first; a P5 case starts only once its split-benchmark receipt exists, so its parity is always checked.
    todo = sorted((i for i in range(len(plan['cases'])) if not receipt(i).exists()), key=lambda i: plan['cases'][i]['cohort'] == 'p5')
    active = {}
    while todo or active:
        for i, p in list(active.items()):
            if p.poll() is not None:
                del active[i]
                if p.returncode or not receipt(i).exists():
                    save(OUT / 'status.json', dict(status='failed', case=i, code=p.returncode))
                    raise RuntimeError(i)
        ready = [i for i in todo if plan['cases'][i]['cohort'] != 'p5' or bench_loss(plan['cases'][i]) is not None]
        while ready and len(active) < workers and psutil.virtual_memory().available > 1.5 * 2 ** 30:
            i = ready.pop(0)
            todo.remove(i)
            log = (OUT / 'logs').joinpath(f'case_{i:02}.log')
            log.parent.mkdir(exist_ok=True)
            active[i] = subprocess.Popen(['wsl.exe', '--exec', 'unshare', '-rn', 'env', '-i', 'HOME=/tmp', 'PATH=/usr/bin:/bin',
                                          'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'NUMBA_NUM_THREADS=1',
                                          PY, '-I', '-B', '-u', 'reports/scripts/' + SCRIPT.name, 'worker', str(i)],
                                         cwd=ROOT, stdout=log.open('ab'), stderr=subprocess.STDOUT)
            time.sleep(20)
        done = sum(receipt(i).exists() for i in range(len(plan['cases'])))
        save(OUT / 'status.json', dict(status='running', completed=done, total=len(plan['cases']), active=sorted(active)))
        time.sleep(30)
    review()
    save(OUT / 'status.json', dict(status='complete', completed=len(plan['cases']), total=len(plan['cases'])))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'lock':
        lock()
    elif cmd == 'worker':
        worker(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == 'run':
        run(int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 2)
    elif cmd == 'review':
        print(json.dumps(review(), indent=1))

"""Benchmark public Kaggle notebook policies offline on the frozen local simulator (plan step K1).

Notebooks were downloaded with `kaggle kernels pull` into public_benchmark_20261206/notebooks/<slug>/ and
statically scanned first (scan_public_notebooks.py: numpy + stdlib only, no network/subprocess/exec/encoded code).
Each worker runs inside `unshare -rn`, i.e. with no network. Notebook cells are executed one by one, skipping the
Kaggle data-path setup cell, with a stub kaggle_evaluation.smart_buildings_inference_server (Policy base class as in
the official module, no-op server). The episode loop, scoring and per-device accounting are the existing
energy_campaign_worker; arm 'V12' is unchanged V12 (its cached training trace is checked step by step by the worker).

  scheduler (WSL):  python run_public_benchmark.py [--workers N]   # runs plan.json tasks, default max 3 workers
  smoke (WSL):      python run_public_benchmark.py --smoke    # 48-step check of every arm on one case
No upload, no submission, no tuning: this only measures existing public code."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import energy_campaign_worker as b

OUT = b.REPO / 'experiments/round2/public_benchmark_20261206'
SCRIPT = Path(__file__).resolve()
STUB = OUT / 'stub'
STUB_SRC = '''"""Stub of kaggle_evaluation.smart_buildings_inference_server for offline benchmarking.
Policy matches the official base class (stores building_meta_data and action_spec); the server does nothing."""
import abc


class Policy(abc.ABC):
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec

    @abc.abstractmethod
    def get_action(self, obs):
        raise NotImplementedError


class SmartBuildingsInferenceServer:
    def __init__(self, policy_class=None):
        self.policy_class = policy_class

    def run(self, *args, **kwargs):
        return None
'''


def ensure_stub():
    d = STUB / 'kaggle_evaluation'; d.mkdir(parents=True, exist_ok=True)
    (d / '__init__.py').write_text('')
    (d / 'smart_buildings_inference_server.py').write_text(STUB_SRC)


def load_notebook_policy(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    if str(STUB) not in sys.path: sys.path.insert(0, str(STUB))
    ns = {'__name__': 'public_notebook', 'DATA_ROOT': Path('.')}
    for i, src in enumerate(cells):
        if '/kaggle/input' in src and 'DATA_ROOT' in src and 'class ' not in src:
            continue  # Kaggle data-path setup cell
        exec(compile(src, f'{Path(nb_path).name}#cell{i}', 'exec'), ns)
    return ns['SubmissionPolicy']


class Wrapped:
    """Gives the worker the attributes it reads from V12 policies (counters are V12-specific, so 0 here)."""
    def __init__(self, cls, meta, spec):
        self.inner = cls(meta, spec)
        self.comfort_now_idx = list(meta['observation_field_names']).index('comfort_mode_now')
        self.changed_steps = self.offhour_steps = self.pump_off_steps = 0

    def get_action(self, obs):
        return self.inner.get_action(obs)


def worker(taskpath):
    root = taskpath.parent.parent; arm = root.name
    plan = b.read(OUT / 'plan.json'); m = plan['models'][arm]
    assert b.sha(b.REPO / m['path']) == m['sha256'], 'notebook changed since plan'
    b.OUT = root
    if m['kind'] == 'notebook':
        ensure_stub(); cls = load_notebook_policy(b.REPO / m['path'])
        b.make_policy = lambda parent: (lambda meta, spec, arm_name: Wrapped(cls, meta, spec))
    b.worker(taskpath)


def run(smoke, workers=3):
    import psutil
    if os.name != 'posix': raise RuntimeError('Run in WSL')
    plan = b.read(OUT / 'plan.json'); base = b.read(b.REPO / 'experiments/round2/state_machine_v2_20261205/plan.json')
    for arm, m in plan['models'].items():
        assert b.sha(b.REPO / m['path']) == m['sha256']
        b.write(OUT / arm / 'plan.json', base)
    # Task 'arm' label: 'V12' only for the unchanged-V12 arm, so the worker's cached-trace and shadow-action parity
    # checks apply to V12 alone; notebook arms use 'nb' (the label is ignored by the notebook factory).
    lab = lambda arm: 'V12' if plan['models'][arm]['kind'] == 'v12' else 'nb'
    tasks = []
    if smoke:
        for arm in plan['models']: tasks.append((arm, dict(plan['cases'][0], group='smoke', arm=lab(arm), steps=48)))
    else:  # notebook arms first (case by case), unchanged V12 last: its losses are already in the cached training traces
        order = sorted(plan['models'], key=lambda arm: plan['models'][arm]['kind'] == 'v12')
        for v12_pass in (False, True):
            for case in plan['cases']:
                for arm in order:
                    if (plan['models'][arm]['kind'] == 'v12') == v12_pass:
                        tasks.append((arm, dict(case, group='bench', arm=lab(arm), steps=8640)))
    status = OUT / ('smoke_status.json' if smoke else 'status.json')
    active, completed = [], set()
    while len(completed) < len(tasks):
        for item in active[:]:
            code = item['process'].poll()
            if code is None: continue
            item['log'].close(); active.remove(item)
            arm, t = tasks[item['key']]
            if code:
                b.write(status, dict(status='failed', arm=arm, task=t, returncode=code, updated_at=time.time()))
                for x in active: x['process'].wait()
                raise RuntimeError(f'worker failed {arm} {t}')
            b.OUT = OUT / arm; b.verify(t); completed.add(item['key'])
        for i, (arm, t) in enumerate(tasks):
            if i in completed or any(x['key'] == i for x in active): continue
            root = OUT / arm
            if (root / 'jobs' / b.key(t)).with_suffix('.json').exists():
                b.OUT = root; b.verify(t); completed.add(i); continue
            if len(active) >= workers or psutil.virtual_memory().available / 2**30 < (2.5 if active else 1.25): break
            task = root / 'tasks' / (b.key(t) + '.json'); b.write(task, t); log = (root / (b.key(t) + '.log')).open('a')
            p = subprocess.Popen(['unshare', '-rn', sys.executable, '-u', str(SCRIPT), '--task', str(task)], stdout=log, stderr=subprocess.STDOUT)
            active.append(dict(key=i, process=p, log=log))
        b.write(status, dict(status='running', completed=len(completed), total=len(tasks),
                             active=[dict(arm=tasks[x['key']][0], task=tasks[x['key']][1]) for x in active], updated_at=time.time()))
        if len(completed) < len(tasks): time.sleep(10)
    b.write(status, dict(status='complete_verified', completed=len(tasks), total=len(tasks), updated_at=time.time()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=Path); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    worker(a.task.resolve()) if a.task else run(a.smoke, a.workers)

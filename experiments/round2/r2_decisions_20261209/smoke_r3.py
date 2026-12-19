import sys, os, random
sys.path.insert(0, '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts')
import numpy as np
import run_round2_elreyleon_guards as dev
import elreyleon_guards_r3 as r3
w = dev.worker
plan = w.read(dev.OUT / 'plan.json'); case = plan['cases'][18]
dev.benchmark.STUB = dev.ROOT / 'elreyleon_r3_smoke_stub'; dev.benchmark.ensure_stub()
cls = r3.make(dev.rescan.load_policy(w.REPO / plan['model']['path']))
os.chdir(w.ROOT); sys.path.insert(0, str(w.ROOT))
from smart_buildings import evaluate as ev
random.seed(20261202); np.random.seed(20261202)
folder = w.ROOT / case['scenarios'] / case['building'] / case['weather']
env = ev.load_hybrid_environment(folder / 'config.gin'); spec = env.action_spec()
p = cls(ev.create_building_meta_data(env, folder), spec); obs, _ = env.reset()
rel = 0
for i in range(1728):
    obs, r, d, t, _ = env.step(ev.validate_action(p.get_action(obs), spec)); rel += int(p.released.sum())
print('guarded_steps', p.stats.get('guarded_steps', 0), 'errors', p.controller_errors, p.guard_stats, 'released zone-steps', rel)

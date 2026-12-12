"""Diagnostic (dev cases only, exposed): precision of R2 confirm/veto decisions against simulator occupancy truth.

Runs g_m1_r2 on a dev case (elreyleon_guards_20261208 plan index) and logs every release candidate R2 sees:
step, hour, weekday, zone, area, credited departures, capacity, building count and peak, reference and recent
learned load, decision. Truth: simulator average_occupancy of that zone at the candidate step and over the next
12 steps. Output: experiments/round2/r2_decisions_20261209/<case>.json. Not a performance run; used only to design
a later candidate, which must be confirmed on a fresh cohort.
"""
import datetime
import json
import os
import random
import sys

import numpy as np

import elreyleon_guards as guards
import run_round2_elreyleon_guards as dev

worker, rescan, benchmark = dev.worker, dev.rescan, dev.benchmark
OUT = dev.ROOT / 'r2_decisions_20261209'


def main(index):
    plan = worker.read(dev.OUT / 'plan.json')
    case = plan['cases'][index]
    out = OUT / (dev.case_key(case) + '.json')
    if out.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark.STUB = OUT / 'stub'
    benchmark.ensure_stub()
    base = guards.make(rescan.load_policy(worker.REPO / plan['model']['path']), ('M1', 'R2'))

    class Logged(base):
        def reset(self):
            super().reset()
            self.log = []

        def _sense(self, obs):
            before = dict(self.pending)
            conf, veto = self.confirmed.copy(), self.vetoed.copy()
            super()._sense(obs)
            count = float(obs[self.count_col]) if self.count_col is not None else np.nan
            hist = list(self.load_history)
            recent = np.mean(hist[-3:], axis=0) if hist else np.array(self.load)
            for j, (start, ref, credit) in self.pending.items():
                if j not in before:
                    self.log.append(dict(kind='pending', k=self.k, zone=int(j), credit=credit, ref_load=ref,
                                         count=count, peak=float(self.peak), capacity=self._capacity()))
            for j in np.flatnonzero(self.confirmed & ~conf):
                self.log.append(dict(kind='confirmed', k=self.k, zone=int(j), drop=float(before[int(j)][1] - recent[j])
                                     if int(j) in before else None, count=count))
            for j in np.flatnonzero(self.vetoed & ~veto):
                self.log.append(dict(kind='vetoed', k=self.k, zone=int(j), drop=float(before[int(j)][1] - recent[j])
                                     if int(j) in before else None, count=count))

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
    policy = Logged(ev.create_building_meta_data(env, folder), spec)
    zone_of = {device: z.zone_id for z in env.building.zones for device in z.devices}
    obs, _ = env.reset()
    people = np.zeros((8640, policy.nz), dtype=np.float32)
    epochs = np.zeros(8640)
    loss = 0.0
    for i in range(8640):
        obs, reward, done, truncated, _ = env.step(ev.validate_action(policy.get_action(obs), spec))
        info, _ = env.get_reward_info_and_response()
        loss -= float(reward)
        epochs[i] = info.start_timestamp.seconds
        for j, zone in enumerate(policy.zones):
            people[i, j] = info.zone_reward_infos[zone_of[zone]].average_occupancy
    frozen = worker.read(dev.OUT / 'g_m1_r2' / (dev.case_key(case) + '.json'))['means']['loss']
    assert abs(loss / 8640 - frozen) == 0.0, (loss / 8640, frozen)
    rows = []
    for e in policy.log:
        # policy.k counts decisions; the action at decision k is applied at env step k (0-based)
        s, j = e['k'], e['zone']
        t = datetime.datetime.fromtimestamp(epochs[min(s, 8639)], datetime.timezone.utc)
        e.update(hour=t.hour + t.minute / 60, weekday=t.weekday(), area=float(policy.area[j]),
                 people_now=float(people[min(s, 8639), j]),
                 people_next12=float(people[s:s + 12, j].mean()) if s < 8640 else None,
                 occupied_any_next12=bool((people[s:s + 12, j] > 0).any()) if s < 8640 else None)
        rows.append(e)
    worker.write(out, dict(case=case, loss=loss / 8640, frozen=frozen, events=rows))
    print('R2DIAG', dev.case_key(case), len(rows), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))

"""Local Kaggle package for H3 (half carried PI integrals). Builds only; never uploads or submits.

  build   : standalone_policy.py + h3_NOT_QUALIFIED.ipynb + kernel-metadata.DRAFT.json + qualification.json
            in experiments/round2/v13cand_h3_confirm_20261206/kaggle_package/ (reuses build_round2_v13_template
            with its DEST redirected, so the older V13 template directory is untouched).
  parity  : full-episode lockstep replay on one new-building case (WSL simulator). Frozen H3 model and the
            standalone notebook policy receive identical observations; every action must be equal, modes equal,
            and every per-step reward must match the confirmation run's H3 trace.
A notebook is named NOT_QUALIFIED until the locked new-building review passes; upload and leaderboard
submission each need separate explicit user approval."""
import argparse, json, os, random, sys, time
from pathlib import Path
import energy_campaign_worker as b
import build_round2_v13_template as t

CONF = b.REPO / 'experiments/round2/v13cand_h3_confirm_20261206'
DEST = CONF / 'kaggle_package'
MODEL = CONF / 'models/h3_half_integral.py'
MODEL_SHA = '5465f024788c804b7eba3d175747a3549e79181914f17f6d8cab8794e1060f71'
CASE = dict(building='building_2026120400', weather='denver_7', scenarios='smart_buildings/holdout_deployment_gate_20261204')


def build():
    assert b.sha(MODEL) == MODEL_SHA, 'frozen H3 source changed'
    t.DEST = DEST
    t.build(str(MODEL))
    nbp = DEST / 'h3_NOT_QUALIFIED.ipynb'
    (DEST / 'v13_template_NOT_QUALIFIED.ipynb').replace(nbp)
    v12 = b.ROOT / 'policies/V12.py'
    src = (DEST / 'standalone_policy.py').read_text()
    assert src.startswith(v12.read_text()) and MODEL.read_text() in src, 'standalone is not V12 + frozen H3 verbatim'
    # The template places V12's `from __future__ import annotations` mid-cell, which fails to compile
    # (ast.parse accepts it; compile() does not). Hoist it to the first line, as in the working V12 notebook.
    FUT = 'from __future__ import annotations\n'
    d = json.loads(nbp.read_text()); code = ''.join(d['cells'][0]['source'])
    assert code.count(FUT) == 1 and src.count(FUT) == 1
    code = FUT + code.replace(FUT, '', 1)
    compile(code, 'h3_notebook', 'exec')
    assert src.replace(FUT, '', 1) in code, 'notebook policy code differs from standalone_policy.py'
    d['cells'][0]['source'] = code.splitlines(True)
    d['cells'].insert(0, dict(id='about', cell_type='markdown', metadata={}, source=[
        'H3 candidate: V12 occupied core with a four-mode supervisor; carried zone-PI integrals halved at the recovery-to-occupied handover. '
        'Self-contained; no internet; reads only the attached competition input.']))
    nbp.write_text(json.dumps(d))
    b.write(DEST / 'kernel-metadata.DRAFT.json', dict(
        id='OWNER/KERNEL-SLUG-TO-BE-APPROVED', title='TO BE APPROVED', code_file='submission.ipynb', language='python',
        kernel_type='notebook', is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
        dataset_sources=[], kernel_sources=[], competition_sources=['neurips-2026-smart-buildings'], model_sources=[]))
    b.write(DEST / 'qualification.json', dict(
        qualified=False, candidate='H3: arm C, carried zone-PI integrals x0.5 at RECOVERY->OCCUPIED handover',
        model_path=MODEL.relative_to(b.REPO).as_posix(), model_sha256=MODEL_SHA,
        v12_core_sha256=b.sha(v12), standalone_sha256=b.sha(DEST / 'standalone_policy.py'), notebook_sha256=b.sha(nbp),
        decision_rule='experiments/round2/v13cand_h3_confirm_20261206/frozen_execution_protocol.json: mean loss change <= -1% AND every case <= +25% on 27 new-building cases',
        blocked_by=['new-building review not yet passed', 'full-episode action parity not yet recorded',
                    'user approval for upload (destination kernel and payload) not given',
                    'user approval for leaderboard submission not given'],
        notebook_checks=['compile() of the full cell passes', 'policy code equals standalone_policy.py (future import hoisted)'],
        notes=['H3 failed the stricter 5% per-case gate on training cases; the Kaggle decision uses the mean criterion approved by the user.',
               'Notebook layout copies the template used by the working V12 Round Two notebook (inference server, competition input).']))
    print('built', DEST)


def parity(steps):
    import numpy as np
    os.chdir(b.ROOT); sys.path.insert(0, str(b.ROOT))
    from numba import njit
    from smart_buildings import evaluate as ev
    import pandas as pd

    @njit
    def seed(n): np.random.seed(n)
    random.seed(20261202); np.random.seed(20261202); seed(20261202)
    folder = b.ROOT / CASE['scenarios'] / CASE['building'] / CASE['weather']
    env = ev.load_hybrid_environment(folder / 'config.gin'); meta = ev.create_building_meta_data(env, folder); spec = env.action_spec()
    core = b.load('frozen_v12_pkg', b.ROOT / 'policies/V12.py')
    assert b.sha(MODEL) == MODEL_SHA
    p = b.load('frozen_h3_pkg', MODEL).make_policy(core.FinalPolicy)(meta, spec, 'combined')
    ns = {'__name__': 'standalone_h3'}
    exec(compile((DEST / 'standalone_policy.py').read_text(), 'standalone_policy.py', 'exec'), ns)
    q = ns['CandidatePolicy'](meta, spec, 'combined')
    ref = pd.read_csv(CONF / 'h3_half_integral/jobs' / f"screen__{CASE['building']}__{CASE['weather']}__combined.csv")
    obs, _ = env.reset(); modes = {}; tq = 0.0; start = time.monotonic(); worst = 0.0
    for i in range(steps):
        a = p.get_action(obs.copy())
        tick = time.perf_counter(); z = q.get_action(obs.copy()); tq += time.perf_counter() - tick
        assert set(a) == set(z) and all(np.array_equal(a[k], z[k]) for k in a), f'action mismatch at step {i}'
        assert p.mode == q.mode, f'mode mismatch at step {i}'
        modes[p.mode] = modes.get(p.mode, 0) + 1
        obs, reward, end, trunc, _ = env.step(a)
        worst = max(worst, abs(float(reward) - float(ref.reward[i])))
        assert np.isclose(float(reward), float(ref.reward[i]), rtol=1e-6, atol=1e-9), f'reward differs from confirmation trace at step {i}'
        if (i + 1) % 864 == 0: print('PARITY', i + 1, '/', steps, flush=True)
    assert {'OFF', 'WEEKEND', 'RECOVERY', 'OCCUPIED'} <= set(modes), modes
    out = dict(status='exact_action_parity_and_trace_match', case=CASE, steps=steps, modes=modes,
               max_abs_reward_diff=worst, standalone_controller_seconds=round(tq, 2), wall_seconds=round(time.monotonic() - start, 1),
               model_sha256=MODEL_SHA, standalone_sha256=b.sha(DEST / 'standalone_policy.py'),
               notebook_sha256=b.sha(DEST / 'h3_NOT_QUALIFIED.ipynb'),
               reference_trace=f"h3_half_integral/jobs/screen__{CASE['building']}__{CASE['weather']}__combined.csv")
    b.write(DEST / 'parity.json', out); print(json.dumps(out, indent=1))


def release():
    """Local only: creates submission.ipynb when the locked review passed and parity matches the current files.
    Does not upload, does not submit, does not choose the destination kernel."""
    q = b.read(DEST / 'qualification.json'); p = b.read(DEST / 'parity.json'); r = b.read(CONF / 'review.json')
    nbp = DEST / 'h3_NOT_QUALIFIED.ipynb'
    assert r['complete'] == r['n'] == 27 and r['passed'] is True, 'new-building review has not passed'
    assert r['mean_loss_change_percent'] <= -1 and not r['cases_over_25pct']
    assert p['status'] == 'exact_action_parity_and_trace_match' and p['steps'] == 8640
    assert b.sha(MODEL) == MODEL_SHA == q['model_sha256'] == p['model_sha256']
    assert b.sha(DEST / 'standalone_policy.py') == q['standalone_sha256'] == p['standalone_sha256']
    assert b.sha(nbp) == q['notebook_sha256'] == p['notebook_sha256']
    (DEST / 'submission.ipynb').write_bytes(nbp.read_bytes())
    q.update(qualified=True, review_sha256=b.sha(CONF / 'review.json'), submission_sha256=b.sha(DEST / 'submission.ipynb'),
             blocked_by=[x for x in q['blocked_by'] if 'review' not in x])
    b.write(DEST / 'qualification.json', q)
    print('LOCAL_RELEASE_ONLY_NO_UPLOAD', q['submission_sha256'], 'remaining:', q['blocked_by'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('command', choices=['build', 'parity', 'release']); ap.add_argument('--steps', type=int, default=8640)
    a = ap.parse_args()
    {'build': build, 'release': release}.get(a.command, lambda: parity(a.steps))()

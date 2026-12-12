"""Build a self-contained Fitlab package without changing Round One inputs."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import zipfile

REPO = Path(__file__).resolve().parents[2]
COMMIT = '1fb75606d12e016463fbc63de704967c5b2bf9d5'


def main():
    upstream = REPO / 'experiments/round2/upstream'
    actual = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT:
        raise ValueError('Upstream version differs; review it before preparing')
    audit_path = REPO/'experiments/round2/kaggle_data_audit_20261202.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if audit['status'] != 'matched_public_package':
        raise ValueError('Kaggle data comparison has not passed')
    folder = REPO / 'experiments/round2/baselines_20261202_v2'
    if folder.exists():
        raise FileExistsError('Package already exists; preserve it: ' + str(folder))
    folder.mkdir(parents=True)
    for file in upstream.rglob('*'):
        relative = file.relative_to(upstream)
        if file.is_file() and '.git' not in relative.parts and '__pycache__' not in relative.parts:
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
    for policy, origin in [('V10', 'damper12_mid'), ('V12', 'kaggle_projected_reserve20')]:
        target = folder / 'policies' / (policy + '.py')
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(REPO / 'experiments/submission' / origin / 'submission_policy.py', target)
    shutil.copy2(REPO/'reports/scripts/run_round2_baselines.py', folder/'run_round2_baselines.py')
    shutil.copy2(audit_path, folder/'kaggle_data_audit.json')
    scenarios = sorted((folder/'smart_buildings/training_scenarios').glob('*/*/config.gin'))
    if len(scenarios) != 30:
        raise ValueError('Expected 30 upstream training scenarios')
    def task(config, policy, steps):
        return dict(building=config.parent.parent.name, weather=config.parent.name,
                    policy=policy, steps=steps, seed=20261202)
    pilot = [p for p in scenarios if p.parent.parent.name == 'building_train_1'
             and p.parent.name in ('fairbanks_1', 'phoenix_5', 'singapore_8', 'atlanta_2')]
    if len(pilot) != 4:
        raise ValueError('Pilot scenarios missing')
    stages = dict(smoke=[task(pilot[0], p, 48) for p in ('V10', 'V12')],
                  pilot=[task(s, p, 4032) for s in pilot for p in ('V10', 'V12')],
                  training=[task(s, p, 8640) for s in scenarios for p in ('V10', 'V12')])
    (folder/'setup_fitlab.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv-round2
.venv-round2/bin/python -m pip install -e .
.venv-round2/bin/python -m pip check
.venv-round2/bin/python run_round2_baselines.py check
echo 'Setup ready. Run smoke, then pilot. Training is a separate explicit step.'
''', encoding='utf-8', newline='\n')
    files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(folder.rglob('*')) if p.is_file()}
    manifest = dict(schema=1, upstream_url='https://github.com/smart-buildings-2026/starter-kit',
                    upstream_commit=COMMIT, files=files, stages=stages,
                    kaggle_version_match=audit,
                    purpose='Pinned upstream V10/V12 paired remeasurement, not independent paper confirmation',
                    advance='Inspect pilot comfort, energy, carbon and action validity before explicitly starting training. No automatic candidate export.',
                    publication='Round One paper/results frozen. Public Round One scores are historical after leaderboard reset.')
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    output = REPO/'experiments/deployment/hvac-round2-baselines.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(folder.rglob('*')):
            if file.is_file():
                archive.write(file, file.relative_to(folder).as_posix())
    print(json.dumps(dict(package=str(output), bytes=output.stat().st_size,
                          sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                          files=len(files), tasks={k: len(v) for k,v in stages.items()}), indent=2))


if __name__ == '__main__':
    main()

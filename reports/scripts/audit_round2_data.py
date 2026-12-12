"""Compare a downloaded Kaggle package with pinned upstream, without executing it."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


def audit(archive, upstream):
    shared = []
    extra = []
    changed = []
    raw_identical = 0
    with zipfile.ZipFile(archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive members')
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name:
                raise ValueError('Unsafe archive member')
            if not name.startswith('smart_buildings/'):
                continue
            counterpart = upstream/name
            if not counterpart.is_file():
                extra.append(name)
                continue
            a, b = counterpart.read_bytes(), z.read(name)
            if a == b:
                raw_identical += 1
            # Only text may normalize line endings. Geometry/weather binaries
            # must match byte-for-byte; never normalize binary arrays.
            if counterpart.suffix in ('.py', '.pyi', '.proto', '.gin', '.yaml', '.csv', '.md', '.txt', '.json'):
                a, b = a.replace(b'\r\n', b'\n'), b.replace(b'\r\n', b'\n')
            if a != b:
                changed.append(name)
            shared.append(name)
        upstream_training = {p.relative_to(upstream).as_posix()
                             for p in (upstream/'smart_buildings/training_scenarios').rglob('*')
                             if p.is_file()}
        missing_training = sorted(upstream_training-set(names))
        critical = ['smart_buildings/evaluate.py',
                    'smart_buildings/smart_control/simulator/boiler.py',
                    'smart_buildings/smart_control/simulator/hot_water_system.py',
                    'smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py']
        missing_critical = sorted(set(critical)-set(shared))
        return dict(status='matched_public_package' if not (changed or missing_training or missing_critical) else 'mismatch',
                    zip_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                    zip_files=len(names), shared_files=len(shared), raw_identical=raw_identical,
                    changed=changed, missing_training=missing_training,
                    missing_critical=missing_critical, kaggle_only_smart_buildings=extra,
                    scope='Downloaded public files only. Hidden scoring inputs and runtime image are unverified.',
                    text_comparison='LF/CRLF normalized for text only; binary files compared exactly')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip', type=Path)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = audit(args.zip, args.upstream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='kaggle_only_smart_buildings'}, indent=2))
    if report['status'] != 'matched_public_package':
        raise SystemExit(1)

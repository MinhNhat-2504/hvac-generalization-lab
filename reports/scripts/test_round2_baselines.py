"""Evidence integrity checks: wrong runs must never be silently resumed."""
import csv
import importlib.util
import json
from pathlib import Path
import uuid
import unittest
import zipfile

from audit_round2_data import audit

spec = importlib.util.spec_from_file_location('r2', Path(__file__).with_name('run_round2_baselines.py'))
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)


class IntegrityTest(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[2]/'experiments/round2/test_tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        # Keep small fixtures under ignored experiments. Windows' sandbox ACLs
        # on tempfile-created directories can reject even the creating process.
        self.root = scratch/uuid.uuid4().hex
        self.root.mkdir()
        self.task = dict(building='b', weather='w', policy='V10', steps=2, seed=42)
        r2.write(self.root/'manifest.json', {'files': {}})
        folder = self.root/'results/smoke'
        folder.mkdir(parents=True)
        self.trace = folder/'b__w__V10.csv'
        self.write_trace([(300, -.6, .2, .2, .2, 1), (600, -.6, .2, .2, .2, 1)])
        self.value = dict(status='complete_verified', task=self.task,
                          manifest_sha256=r2.digest(self.root/'manifest.json'),
                          trace_sha256=r2.digest(self.trace), loss=.6)
        self.save_result()

    def write_trace(self, rows):
        with self.trace.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('epoch', 'reward', 'comfort', 'energy', 'carbon', 'occupancy'))
            writer.writerows(rows)

    def save_result(self):
        r2.write(self.trace.with_suffix('.json'), self.value)

    def test_valid_completed_episode(self):
        self.assertEqual(r2.verify_result(self.root, 'smoke', self.task)['loss'], .6)

    def test_trace_tampering(self):
        with self.trace.open('a') as handle:
            handle.write('900,-.6,.2,.2,.2,1\n')
        with self.assertRaisesRegex(ValueError, 'Trace changed'):
            r2.verify_result(self.root, 'smoke', self.task)

    def test_changed_manifest(self):
        r2.write(self.root/'manifest.json', {'files': {}, 'version': 'different'})
        with self.assertRaisesRegex(ValueError, 'identity'):
            r2.verify_result(self.root, 'smoke', self.task)

    def test_incomplete_rollout_even_with_matching_hash(self):
        self.write_trace([(300, -.6, .2, .2, .2, 1)])
        self.value['trace_sha256'] = r2.digest(self.trace)
        self.save_result()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            r2.verify_result(self.root, 'smoke', self.task)

    def test_changed_reward_accounting(self):
        self.write_trace([(300, -.8, .2, .2, .2, 1), (600, -.8, .2, .2, .2, 1)])
        self.value.update(trace_sha256=r2.digest(self.trace), loss=.8)
        self.save_result()
        with self.assertRaisesRegex(ValueError, 'decomposition'):
            r2.verify_result(self.root, 'smoke', self.task)

    def test_source_manifest_cannot_escape_root(self):
        r2.write(self.root/'manifest.json', {'files': {'../outside.py': 'invalid'}})
        with self.assertRaisesRegex(ValueError, 'Source/input'):
            r2.check(self.root)

    def test_audit_normalizes_text_but_not_binary(self):
        source = self.root/'upstream'
        path = source/'smart_buildings/evaluate.py'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'hello\r\n')
        binary = source/'smart_buildings/grid.npy'
        binary.write_bytes(b'\x00\r\n\xff')
        archive = self.root/'data.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('smart_buildings/evaluate.py', b'hello\n')
            z.writestr('smart_buildings/grid.npy', b'\x00\n\xff')
        report = audit(archive, source)
        self.assertEqual(report['changed'], ['smart_buildings/grid.npy'])

    def test_audit_missing_inputs_cannot_pass(self):
        source = self.root/'upstream'
        source.mkdir()
        archive = self.root/'empty.zip'
        with zipfile.ZipFile(archive, 'w'):
            pass
        self.assertEqual(audit(archive, source)['status'], 'mismatch')

    def test_audit_rejects_archive_path_escape(self):
        archive = self.root/'unsafe.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('../escape.py', b'')
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            audit(archive, self.root)


if __name__ == '__main__':
    unittest.main()

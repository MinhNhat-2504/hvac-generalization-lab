from pathlib import Path
import hashlib,json,sys,unittest,uuid,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/scripts'))
import run_paper_lastmile as runner

class LastmileTests(unittest.TestCase):
    def folder(self):
        p=Path(__file__).resolve().parents[1]/'experiments/runs/lastmile_coordinator_tests'/uuid.uuid4().hex
        p.mkdir(parents=True);return p
    def test_duplicate_coordinator_lock_rejected_then_released(self):
        path=self.folder()/'coordinator.lock';first=runner.acquire_lock(path)
        try:
            with self.assertRaises(RuntimeError):runner.acquire_lock(path)
        finally:first.close()
        second=runner.acquire_lock(path);second.close()
    def test_smoke_or_generator_without_status_blocks_duplicate_launch(self):
        from unittest.mock import patch
        from types import SimpleNamespace as S
        import psutil
        repo=self.folder()
        p=S(pid=999999,info={'cmdline':['python','reports/scripts/run_paper_final_transfer.py','smoke']},status=lambda:psutil.STATUS_RUNNING,cwd=lambda:str(repo))
        with patch.object(psutil,'process_iter',return_value=[p]):self.assertEqual(runner.live_pipelines(repo),[999999])
    def test_existing_result_bundle_verified_and_corruption_rejected(self):
        repo=self.folder();name=(runner.DEV/'verified_review.json').as_posix();payload=b'{"status":"complete_verified"}'
        p=repo/name;p.parent.mkdir(parents=True);p.write_bytes(payload)
        zpath=repo/'results.zip';manifest={'files_sha256':{name:hashlib.sha256(payload).hexdigest()}}
        with zipfile.ZipFile(zpath,'w') as z:z.writestr(name,payload);z.writestr('manifest.json',json.dumps(manifest))
        runner.bundle(repo,'unused.py',zpath)
        p.write_bytes(b'changed')
        with self.assertRaises(ValueError):runner.bundle(repo,'unused.py',zpath)
        bad=repo/'bad.zip'
        with zipfile.ZipFile(bad,'w') as z:z.writestr(name,b'corrupt');z.writestr('manifest.json',json.dumps(manifest))
        with self.assertRaises(ValueError):runner.bundle(repo,'unused.py',bad)
if __name__=='__main__':unittest.main()

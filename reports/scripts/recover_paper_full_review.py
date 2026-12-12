"""Recover completed development review only; never change locked runner or rerun episodes."""
import argparse
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import sys

def install_review_helper(repo,runner):
    import run_paper_robustness as old
    prior=runner.read(repo/'reports/paper_submission/generated/robustness/plan.json')
    name='reports/scripts/run_paper_robustness.py'
    if runner.sha(repo/name)!=prior['code_sha256'][name]:raise ValueError('original morning helper source differs')
    runner.morning_compare=old.morning_compare
    return dict(helper_source=name,helper_sha256=runner.sha(repo/name),semantics='Original exposure checks and max(1e-6,.001*abs(reference)) failure rule; runtime name binding for review only')

def recover(repo,output):
    import run_paper_full_factorial as runner
    from run_paper_lastmile import acquire_lock,live_workers,bundle
    repo=repo.resolve();os.chdir(repo);root=repo/runner.RUN
    lock=acquire_lock(root/'review_recovery.lock')
    try:
        if live_workers(repo,runner.RUN):raise RuntimeError('development worker still alive; preserve it')
        plan=runner.read(repo/runner.PLAN);runner.check_sources(repo,plan)
        evidence=install_review_helper(repo,runner)
        for task in plan['smoke_tasks']:
            result=root/'jobs'/(runner.key(task)+'.result.json')
            runner.item_valid(dict(task=task,result=result,kind=task['kind']),repo,plan)
        # All40full records/traces/meters must validate before metadata is repaired.
        runner.review(repo,plan)
        previous=root/'status_before_review_recovery.json'
        if not previous.exists() and (root/'status.json').exists():previous.write_bytes((root/'status.json').read_bytes())
        record=dict(status='review_only_recovery_verified',updated_at=datetime.now(timezone.utc).isoformat(),
            plan_sha256=runner.sha(repo/runner.PLAN),locked_runner_sha256=runner.sha(repo/'reports/scripts/run_paper_full_factorial.py'),
            reason='All45episodes completed; original review lacked morning_compare name',helper=evidence,
            executed_episodes=0,controller_changed=False,locked_sources_changed=False,
            original_coordinator_returncode_may_remain_failed=True)
        runner.write(root/'review_recovery.json',record)
        runner.write(root/'status.json',dict(status='complete_verified',completed=45,total=45,active=[],plan_sha256=runner.sha(repo/runner.PLAN),updated_at=record['updated_at'],review_recovered=True))
        if output.exists():bundle(repo,'reports/scripts/run_paper_full_factorial.py',output)
        else:runner.collect(repo,output)
        runner.check_sources(repo,plan)
        print('DEVELOPMENT_REVIEW_RECOVERED_NO_ROLLOUT',str(output),flush=True)
    finally:lock.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();repo=a.repo.resolve();sys.path[:0]=[str(repo),str(repo/'reports/scripts')];recover(repo,a.output.resolve())
if __name__=='__main__':main()

"""Single-instance launcher; retains a Windows byte lock while the queue runs."""
import json
import msvcrt
import os
from pathlib import Path
import time

import run_round2_two_track as campaign
from lock_round2_two_track_inputs import ensure_inputs


if __name__ == "__main__":
    campaign.OUT.mkdir(parents=True, exist_ok=True)
    with (campaign.OUT / "scheduler.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("This campaign already has a scheduler.")
        campaign.replay.write(campaign.OUT / "launch.json", dict(
            pid=os.getpid(), started_at=time.time(), workers=1,
            full_episode_budget=52, smoke_jobs=2, memory_gate_gib=1.5))
        try:
            ensure_inputs()
            original_wait = campaign.ensure_ram
            def wait_and_verify(stage):
                original_wait(stage)
                ensure_inputs()
            campaign.ensure_ram = wait_and_verify
            campaign.run()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

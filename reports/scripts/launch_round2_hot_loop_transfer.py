import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    output = repo / "experiments/round2/hot_loop_transfer_20261207"
    output.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("run_round2_hot_loop_transfer.py")
    with (output / "scheduler.log").open("a") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(runner), "run"],
            cwd=repo,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Hot loop transfer scheduler PID {process.pid}")

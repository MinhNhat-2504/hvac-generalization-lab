"""Wait for the authorized frozen Kaggle control and submit it at most once."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

DIR = Path(__file__).resolve().parent
SLUG = "mnhat2504/sb26-hot-loop-full-frozen-control"
COMPETITION = "neurips-2026-smart-buildings"
NOTEBOOK_HASH = "036faa08959a9579ae121ba80542a2e703930dd73f3434d3e7bdbf317206d094"
MESSAGE = "Unchanged Hot Loop Full Nov14 (penguin069), frozen SHA256 036faa08959a9579; paired Round 2 control for K4-2."
ATTEMPT = DIR / "submission_attempt.json"


def record(name, **payload):
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path = DIR / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def cli(*args):
    proc = subprocess.run(["kaggle", *args], text=True, capture_output=True, timeout=90)
    if proc.returncode:
        raise RuntimeError((proc.stderr + proc.stdout).strip()[-1500:])
    return proc.stdout


def rows(command, *args):
    raw = cli(*command, *args, "--format", "json")
    return json.loads(raw[raw.index("["):])


def existing():
    return next((r for r in rows(("competitions", "submissions", COMPETITION), "--page-size", "10")
                 if r["description"] == MESSAGE), None)


def main():
    assert hashlib.sha256((DIR / "submission.ipynb").read_bytes()).hexdigest() == NOTEBOOK_HASH
    until = time.monotonic() + 9 * 3600
    found = existing()
    while not found and not ATTEMPT.exists() and time.monotonic() < until:
        status = cli("kernels", "status", SLUG)
        if "KernelWorkerStatus.COMPLETE" in status:
            files = cli("kernels", "files", SLUG + "/1")
            if "submission.parquet" not in files:
                raise RuntimeError("Completed v1 has no submission.parquet")
            if existing():
                break
            with ATTEMPT.open("x", encoding="utf-8") as handle:
                json.dump(dict(kernel=SLUG, version=1, notebook_sha256=NOTEBOOK_HASH,
                               description=MESSAGE), handle, indent=2)
            response = cli("competitions", "submit", COMPETITION, "-k", SLUG,
                           "-v", "1", "-f", "submission.parquet", "-m", MESSAGE)
            record("submit_response.json", response=response.strip())
            break
        if not re.search(r"KernelWorkerStatus\.(RUNNING|QUEUED|PENDING)", status):
            raise RuntimeError(status.strip())
        record("remote_status.json", status="waiting_for_notebook_v1")
        time.sleep(45)
    if not found and not ATTEMPT.exists():
        found = existing()
        if not found:
            raise RuntimeError("Notebook v1 timeout")
    until = time.monotonic() + 12 * 3600
    while time.monotonic() < until:
        found = existing()
        if found:
            record("remote_status.json", status="submitted", submission=found)
            if found["status"].rsplit(".", 1)[-1] in {"COMPLETE", "ERROR", "CANCELLED", "FAILED"}:
                return
        else:
            record("remote_status.json", status="waiting_for_submission_receipt")
        time.sleep(90)
    raise RuntimeError("Submission status polling timed out")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        record("remote_status.json", status="needs_review", error=str(error))
        raise

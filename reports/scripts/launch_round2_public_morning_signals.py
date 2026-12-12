import os,sys,subprocess
from pathlib import Path
repo=Path(__file__).resolve().parents[2];os.chdir(repo);out=repo/'experiments/round2/morning_abc_20261205/public_morning_signals';out.mkdir(exist_ok=True)
with (out/'scheduler.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',str(repo/'reports/scripts/measure_round2_public_morning_signals.py')],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print('Public signals supervisor PID',p.pid)

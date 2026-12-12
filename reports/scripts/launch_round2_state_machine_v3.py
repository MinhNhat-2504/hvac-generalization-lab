import os,subprocess,sys
from pathlib import Path
repo=Path(__file__).resolve().parents[2];os.chdir(repo)
out=repo/'experiments/round2/state_machine_v3_20261205'
with (out/'scheduler.log').open('a') as log:
 p=subprocess.Popen([sys.executable,'-u',str(repo/'reports/scripts/run_round2_state_machine_v3.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('V3 waiting supervisor PID',p.pid)

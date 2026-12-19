#!/bin/bash
# Detached chain (independent of the VSCode session): finish ablation (resume if killed), then R3.
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python
A=../../experiments/round2/release_ablation_20261209
R=../../experiments/round2/elreyleon_r3_20261209
echo "chain start $(date)" >> $R/chain.log
while pgrep -f run_round2_release_ablation.py >/dev/null; do sleep 60; done
if ! grep -q complete_verified $A/status.json; then
  echo "ablation incomplete, resuming $(date)" >> $R/chain.log
  $PY -u run_round2_release_ablation.py run --workers 3 >> $A/scheduler.log 2>&1
  echo "EXIT $? $(date) (detached resume)" >> $A/launch.log
fi
echo "r3 start $(date)" >> $R/chain.log
$PY -u run_round2_elreyleon_r3.py run --workers 3 >> $R/scheduler.log 2>&1
echo "EXIT $? $(date)" >> $R/launch.log
echo "chain done $(date)" >> $R/chain.log

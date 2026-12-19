#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../../experiments/round2/r2_decisions_20261209/logs
seq 0 38 | xargs -P 4 -I{} bash -c 'unshare -rn /home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u diag_round2_r2_decisions.py {} > ../../experiments/round2/r2_decisions_20261209/logs/{}.log 2>&1 || echo FAIL {}'
echo "EXIT $(date)" >> ../../experiments/round2/r2_decisions_20261209/launch.log
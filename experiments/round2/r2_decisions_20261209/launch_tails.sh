#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in 18 22 24; do
  unshare -rn /home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u diag_round2_r2_decisions.py $i > ../../experiments/round2/r2_decisions_20261209/logs/$i.log 2>&1 || echo FAIL $i
done
echo "EXIT2 $(date)" >> ../../experiments/round2/r2_decisions_20261209/launch.log
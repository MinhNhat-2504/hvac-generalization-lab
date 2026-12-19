#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=../../experiments/round2/elreyleon_guards_20261208
until grep -q '"status": "complete"' $D/review.json 2>/dev/null; do
  grep -q EXIT $D/launch.log 2>/dev/null && ! grep -q '"status": "complete"' $D/review.json 2>/dev/null && { echo "dev stage ended without complete review" >> ../../experiments/round2/elreyleon_p6_20261208/launch.log; exit 1; }
  sleep 60
done
/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u run_round2_elreyleon_p6.py run --workers 4 >> ../../experiments/round2/elreyleon_p6_20261208/scheduler.log 2>&1
echo "EXIT $? $(date)" >> ../../experiments/round2/elreyleon_p6_20261208/launch.log
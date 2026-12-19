#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u run_round2_release_ablation.py run --workers 3 >> ../../experiments/round2/release_ablation_20261209/scheduler.log 2>&1
echo "EXIT $? $(date)" >> ../../experiments/round2/release_ablation_20261209/launch.log
#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u run_round2_elreyleon_p6.py generate 2>&1 | tail -20
#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python
mkdir -p ../../experiments/round2/elreyleon_r3_20261209
$PY -u run_round2_elreyleon_r3.py generate 2>&1 | tail -4
#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python
unshare -rn $PY -u replay_round2_denver_timeline.py unchanged 2>&1 | tail -3 &
unshare -rn $PY -u replay_round2_denver_timeline.py guarded 2>&1 | tail -3 &
wait

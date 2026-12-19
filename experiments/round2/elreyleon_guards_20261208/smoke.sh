#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python
$PY run_round2_elreyleon_guards.py lock || exit 1
unshare -rn $PY -u run_round2_elreyleon_guards.py --task g_m1_r2 18 --steps 1728 &
unshare -rn $PY -u run_round2_elreyleon_guards.py --task g_m1_r1 18 --steps 1728 &
wait
for f in ../../experiments/round2/elreyleon_guards_20261208/g_m1*/*.smoke1728.json; do python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(r['arm'],r['means'],r['guard_stats'],r['guarded_steps'])" $f; done
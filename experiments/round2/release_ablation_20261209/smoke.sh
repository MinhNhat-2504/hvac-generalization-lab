#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python
$PY run_round2_release_ablation.py lock || exit 1
unshare -rn $PY -u run_round2_release_ablation.py --task vn 0 --steps 2000 &
unshare -rn $PY -u run_round2_release_ablation.py --task elrey_off 0 --steps 300 &
wait
python3 -c "
import json,glob
for f in glob.glob('../../experiments/round2/release_ablation_20261209/*/*.smoke*.json'):
    r=json.load(open(f)); print(f.split('/')[-2], r['means'], r['parity_max_abs_diff'], r['audit'], len(r['events']))
"
#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../../experiments/round2/release_audit_20261208/zone_replays
for k in p5__building_2026120806__atlanta_4 p5__building_2026120810__atlanta_4 transfer27__building_2026120554__denver_7; do
  unshare -rn /home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u replay_round2_elreyleon_zones.py $k > ../../experiments/round2/release_audit_20261208/zone_replays/$k.log 2>&1 &
done
wait
echo "EXIT $(date)" >> ../../experiments/round2/release_audit_20261208/zone_replays/done.log

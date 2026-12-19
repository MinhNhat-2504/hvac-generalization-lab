#!/bin/bash
cd '/mnt/d/Project/AI Engineer/hvac-generalization-lab/hvac-generalization-lab/reports/scripts'
/home/minh_nhat/.venvs/hvac-round2-20261202/bin/python -u run_round2_elreyleon_transfer.py run >> '../../experiments/round2/elreyleon_transfer_20261208/scheduler.log' 2>&1
echo "EXIT $? $(date)" >> '../../experiments/round2/elreyleon_transfer_20261208/launch.log'

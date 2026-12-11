#!/bin/bash
# 4 settings x 3 seeds, all in parallel (1 CPU thread each)
cd "$(dirname "$0")"; mkdir -p logs
for v in baseline a_moving b_vel c_gru; do for s in 0 1 2; do
  .venv/bin/python train.py --variant $v --seed $s --steps 2000000 > logs/${v}_s$s.log 2>&1 &
done; done
wait; echo ALL DONE

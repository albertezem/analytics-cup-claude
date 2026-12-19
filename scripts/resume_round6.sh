#!/usr/bin/env bash
# Resume the round-6 runs after a machine restart (skips runs that are still alive).
cd "$(dirname "$0")/.."
F="--trainval 1 --steps 24000 --eval_every 1000 --threads 2 --d 256 --heads 8 --enc 8 --dec 0 --rel_bias 1 --team_id 1 --w_ball_sel 3"
for spec in "final_trainval_s7_k12mix|--seed 7 --K 12 --w_mix 0.5" "final_trainval_s8_k12mix|--seed 8 --K 12 --w_mix 0.5"; do
  name=${spec%%|*}; extra=${spec#*|}
  pgrep -f "name $name " >/dev/null && continue
  res=""; [ -f runs/$name/last.pt ] && res="--resume runs/$name/last.pt"
  OMP_NUM_THREADS=2 nohup .venv/bin/python -m wm.train --name $name $extra $F $res >> runs/$name.out 2>&1 &
done

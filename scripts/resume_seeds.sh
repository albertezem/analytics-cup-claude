#!/usr/bin/env bash
# Resume (or start) the seed runs of the final model after a machine restart.
cd "$(dirname "$0")/.."
for sd in 1 2; do
  name=final_trainval_s$sd
  pgrep -f "name $name " >/dev/null && continue
  extra=""
  [ -f runs/$name/last.pt ] && extra="--resume runs/$name/last.pt"
  OMP_NUM_THREADS=2 nohup .venv/bin/python -m wm.train --name $name --seed $sd --trainval 1 --steps 32000 \
    --eval_every 2000 --threads 2 --d 256 --heads 8 --enc 8 --dec 0 --rel_bias 1 --team_id 1 \
    --w_ball_sel 3 $extra >> runs/$name.out 2>&1 &
done

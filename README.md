# A football world model from broadcast tracking data

A multi-agent transformer that, given the last 2 seconds of all 22 players and the
ball, predicts a **distribution over joint futures for the next 4 seconds**. It is trained from
scratch on a 4-core CPU on SkillCorner's open A-League 2024/25 tracking data (20 matches),
and used for two things:

1. **Simulation and counterfactuals**: roll the game forward, or move a player and see how
   everyone else's predicted movement changes.
2. **Player comparison by counterfactual behaviour**: *two players are similar if, put in the
   same situation, they lead to similar futures.* Each player has a learned identity
   embedding; we insert every player into the same set of real game situations and
   compare the futures the model predicts.

> Status: work in progress, see [`NOTES.md`](NOTES.md) for the running log, all
> experiments and intermediate numbers.

## Results

_Final numbers are filled in when the main training run finishes._

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh data/raw          # SkillCorner open data (~1.8 GB of tracking)
.venv/bin/python -m wm.preprocess          # -> data/processed/*.npz (10 fps arrays)
.venv/bin/python -m wm.baselines --split test
.venv/bin/python -m wm.train --name main --d 256 --heads 8 --enc 8 --dec 0 \
    --rel_bias 1 --team_id 1 --w_ball_sel 3 --steps 40000
.venv/bin/python -m wm.evaluate --ckpt runs/main/best.pt
```

Player comparison (split-half identities, trained on all matches):

```bash
.venv/bin/python -m wm.train --name sim --split_half 1 --no_role 1 --rel_bias 1 --team_id 1 \
    --id_drop 0.05 --steps 24000
.venv/bin/python -m wm.similarity --ckpt runs/sim/last.pt
.venv/bin/python -m wm.sim_figures --map_run runs/sim
```

## Code

| file | purpose |
|---|---|
| `wm/preprocess.py` | SkillCorner JSONL -> compact numpy arrays |
| `wm/data.py` | windowing, canonical orientation, augmentation, identity vocabularies |
| `wm/model.py` | the world model and its loss |
| `wm/train.py` | training loop (bf16 autocast on CPU) |
| `wm/baselines.py`, `wm/metrics.py`, `wm/evaluate.py` | physics baselines and evaluation |
| `wm/rollout.py` | closed-loop simulation beyond the training horizon |
| `wm/counterfactual.py` | move-a-player interventions |
| `wm/similarity.py`, `wm/sim_figures.py` | player comparison by identity swaps, validation, figures |

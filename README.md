# A football world model from broadcast tracking data

A multi-agent transformer that looks at the last **2 seconds** of all 22 players and the
ball and predicts a **probability distribution over joint futures for the next 4 seconds**
(6 scene-level futures with probabilities and per-step uncertainty). It is trained from scratch
on a 4-core CPU, no GPU, on SkillCorner's open A-League 2024/25 broadcast tracking data (20 matches).

On 4 held-out matches it is **40% more accurate than the best physics baseline for players and
28% for the ball** (43% and 33% for an ensemble of five), it can be rolled forward as a simulator, and it can answer
"what if this defender had been 4 m deeper?".

It also powers a **player-comparison method**: *two players are similar if, put in the same
situations, they lead to similar futures.* Every player has a learned identity embedding;
we insert each player into the same 1,200 real game situations, record the futures the
model predicts, and compare these *behavioural signatures*. Learned from disjoint halves of
a player's matches, the two signatures of the same player find each other **39x more often
than chance (top-1 23%, top-5 58% among 168 players)**, more than twice as well as
hand-crafted tracking statistics.

![model predictions](figures/scenes.png)
*Six test scenes. Faint: past 2 s. Dotted: what actually happened in the next 4 s. Solid: the
model's three most likely joint futures (thicker = most likely). Red: team in possession,
blue: defending team, black: ball.*

## 1. The world model

**Data.** 20 matches at 10 fps, ~880k frames with all 22 players. Broadcast tracking only
*sees* ~12.5 of 22 players per frame; the rest are SkillCorner's extrapolations. The model is
trained on both (extrapolated targets get half weight) and we report errors on all targets and
on camera-detected targets only. Windows never cross stoppages or substitutions. Fixed split by
match: 14 train, 2 validation, 4 test.

**Scene representation.** 5 Hz; 10 history steps (2 s) and 20 future steps (4 s). Each scene is
rotated so that the team in possession attacks left-to-right; random left-right mirroring (with
L/R roles swapped) doubles the data.

**Architecture** (7M parameters, `wm/model.py`):
- one token per agent (22 players + ball): an MLP over its 2 s history (position, velocity,
  detected flag, ball height) plus embeddings for team side, role, ball possession,
  **player identity** and **club identity** (identities randomly dropped during training so
  unknown players work);
- 8 transformer layers (width 256, 8 heads) over the 23 agents, with a learned **pairwise
  geometry bias** in every attention layer (relative position, distance, relative velocity,
  same team), as in Scene Transformer / MTR;
- a **joint multimodal decoder**: 6 learned scene-level modes; for each mode every agent gets
  20 future velocities (integrated into a smooth path) with Laplace uncertainties, plus one
  probability per mode. Because all agents share a mode, each mode is a consistent future of
  the whole scene, which is what a simulator needs.

**Training.** Winner-takes-all over joint modes (Laplace NLL of the best mode, with the ball's
error weighted 3x when choosing the winner so that modes specialise on what happens to the ball)
plus mode classification. AdamW, cosine schedule, batch 128, bf16 autocast on CPU
(~0.6 s/step on 2-3 cores).

### Results (test: 4 unseen matches, 16,654 scenes)

| | players ADE | players error @4 s | players ADE, detected only | ball ADE | best of the 6 most likely joint futures: players / ball | mixture NLL players / ball |
|---|---|---|---|---|---|---|
| stand still | 4.12 m | 7.46 m | 4.64 m | 9.87 m | | |
| constant velocity | 2.40 m | 5.81 m | 2.88 m | 10.81 m | | |
| best damped velocity | 2.25 m | 5.12 m | 2.67 m | 7.92 m | | |
| world model, 14 training matches (`main`, 28k steps) | 1.37 m | 3.36 m | 1.65 m | 5.83 m | 1.13 m / 4.52 m | 1.51 / 4.29 |
| world model, 14 train + 2 validation matches (`final`, 32k steps) | 1.34 m | 3.31 m | 1.62 m | 5.70 m | 1.11 m / 4.40 m | 1.45 / 4.23 |
| `final` with 12 futures + mixture-likelihood loss (`k12mix`) | 1.33 m | 3.28 m | 1.60 m | 5.56 m | 1.13 m / 4.46 m | 1.36 / 3.92 |
| **ensemble of 5 (4 `final` seeds + 1 `k12mix`), 36 pooled futures** | **1.28 m** | **3.15 m** | **1.55 m** | **5.33 m** | 1.14 m / 4.64 m | **1.29 / 3.70** |
| **same ensemble merged back to 6 futures** | **1.28 m** | **3.15 m** | **1.55 m** | **5.33 m** | **1.08 m / 4.22 m** | 1.43 / 4.19 |

ADE = mean distance between prediction and truth over the 4 s (prediction = probability-weighted
mean of the futures). Mixture NLL is the proper probabilistic score of the whole predicted
distribution (nats per agent-step, lower is better). The deep ensemble (`wm/ensemble.py`) pools
the futures of independently trained models with equal weight; pooled, it has the best expected
future and by far the best likelihood. Merged back to 6 futures by probability-weighted
clustering of whole-scene trajectories it is the best 6-future model on every accuracy metric,
including the single most likely future (1.35 m vs 1.42 m for `final`). Smaller ensembles and
per-seed numbers are in [`NOTES.md`](NOTES.md).

![error vs horizon](figures/horizon.png)

What mattered (all at 10k steps, test set, full table in [`NOTES.md`](NOTES.md)):
pairwise geometry bias + club identity helped on every metric; doubling width and depth helped
most; ball-weighted mode selection made the ball futures and mode probabilities much better at a
small cost in per-player accuracy; a 4 s history, weight EMA and dropout 0.15 did not help;
temporal attention over the history was ~8x slower on CPU. With only 14 training matches the
model starts to overfit after ~26k steps, and simply adding the 2 validation matches to training
(`final`) improved every test metric more than any architectural change after scaling up.

**As a simulator.** Feeding its own predictions back in (2 s at a time) it stays ahead of
physics baselines up to 12 s (players, `main`: 15.2 m vs 15.8 m error at 12 s; best of 6 sampled
rollouts 11.0 m; with the 3-seed ensemble 10.2 m, ball 13.1 m vs 22.6 m for physics), but beyond its 4 s training horizon its most-likely rollout drifts towards
the baselines: long-range football is genuinely uncertain.

**Counterfactuals.** Shift a player's last 2 s and re-predict. Below, a centre-back is moved
4 m towards his own goal; dashed lines show every agent whose expected path changes by more
than 0.5 m (in the first scene the predicted ball path moves by 1.7 m on average).

![counterfactual](figures/counterfactual.png)

## 2. Comparing players by counterfactual behaviour

**Idea.** If two players are similar, then in the same context they should produce similar
futures. With a world model we can test this literally: keep the situation fixed and swap who
the player is.

**Method** (`wm/similarity.py`).
1. Train the world model with **no role labels** (only a goalkeeper flag), so the identity
   embedding must carry how a player plays, not just where he is listed. Club identity is
   still given, so that team tactics are not attributed to players.
2. Take a fixed probe set of 1,200 real situations (scene + one outfield slot).
3. For every player, insert his identity into the slot of every probe and record the model's
   expected 4 s future for that slot, minus the future predicted for an anonymous player.
   This is the player's **behavioural signature**; distance between signatures (RMS metres)
   is the similarity.

**Validation: split-half re-identification.** Each player gets *two* identities, one learned
only from his odd-numbered matches and one from his even-numbered matches. If signatures
capture stable, player-specific behaviour, the two identities of the same player should be
each other's nearest neighbours.

![similarity](figures/similarity.png)

| method (168 players with both halves) | top-1 | top-5 | mean rank |
|---|---|---|---|
| chance | 0.6% | 3.0% | 84.5 |
| hand-crafted stats (mean/spread of position, speed, sprint share, distance to ball; in & out of possession) | 10.1% | 28.0% | 35.7 |
| **swap signature** | **23.2%** | **57.7%** | **12.5** |
| raw embedding cosine | 22.0% | 44.6% | 15.8 |
| only the player's effect on teammates, opponents and ball | 19.6% | 52.4% | 13.2 |
| within the same position group (chance 3.6% / mean rank 18.1) | 29.2% | | 6.7 |

- Players are re-identified **from their influence on others alone** (19.6% top-1): who is
  in a slot changes how the model expects everyone around him to move.
- Signature distances agree with *observed* behaviour: distances between what players actually
  did relative to an anonymous-player prediction correlate with swap-signature distances
  (Mantel Spearman r = 0.55, p = 0.005).
- Keeping role labels in the model makes identity nearly irrelevant to the prediction (it moves
  predictions by 0.18 m instead of 0.78 m) and halves re-identification: roles explain most
  of what identity would otherwise encode.
- Neighbours are footballing-sensible: 75% of a player's 5 nearest neighbours share his
  position group (chance 18%), e.g. Guillermo May -> Fornaroli, Borrello, Ibusuki, D. Williams
  (all centre-forwards). Teammates are only slightly over-represented (10% vs 9% by chance).
  Left and right versions of a role merge (mirror augmentation), so a left-back can be the
  closest match of a right-back. Full list: `figures/player_similarity.json`.

## Limitations

- 20 matches is little data; the model overfits after ~26k steps, and identities rest on 1-7
  matches per player.
- Broadcast tracking: ~43% of player positions are extrapolated, not observed.
- 4 s horizon; long rollouts lose accuracy fast.
- Similarity is relative to the probe situations used, and there is a small residual
  team-system effect.

## Reproduce

Everything runs on a CPU. Python 3.11+.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh data/raw          # SkillCorner open data (~1.8 GB of tracking)
.venv/bin/python -m wm.preprocess          # -> data/processed/*.npz
.venv/bin/python -m wm.baselines --split test

# world model (~8 h on 2-3 CPU cores; stop around 28k steps)
.venv/bin/python -m wm.train --name main --d 256 --heads 8 --enc 8 --dec 0 \
    --rel_bias 1 --team_id 1 --w_ball_sel 3 --steps 40000 --threads 4
.venv/bin/python -m wm.evaluate --ckpt runs/main/best.pt
.venv/bin/python -m wm.rollout --ckpt runs/main/best.pt
.venv/bin/python -m wm.viz --ckpt runs/main/best.pt
.venv/bin/python -m wm.horizon_fig --eval runs/main/eval_test.json
.venv/bin/python -m wm.counterfactual --ckpt runs/main/best.pt

# player comparison (split-half identities, all 20 matches, ~5 h on 1 core)
.venv/bin/python -m wm.train --name sim --split_half 1 --no_role 1 --rel_bias 1 --team_id 1 \
    --id_drop 0.05 --pdim 48 --steps 24000
.venv/bin/python -m wm.similarity --ckpt runs/sim/last.pt
.venv/bin/python -m wm.sim_figures --map_run runs/sim --runs runs/sim --labels "world model (no role)"
```

## Pretrained checkpoint and comparing another model

Checkpoints (28 MB each); config, player vocabulary and club vocabulary are stored inside the files.
None has seen the 4 test matches (`1886347, 1996435, 2010085, 2015213`).

- `checkpoints/world_model_final_trainval_step32k.pt`: the best model (`final`), trained on train + validation matches.
- `checkpoints/world_model_final_trainval_seed{1,2,4}_step32k.pt`: more copies of `final`
  trained from different random seeds, and `checkpoints/world_model_final_k12mix_seed3_step32k.pt`
  (12 futures, mixture-likelihood loss term); with `final` these make the 5-model ensemble.
- `checkpoints/world_model_main_step28k.pt`: `main`, trained on the 14 training matches only
  (use this one if you want to tune your own model on the 2 validation matches and compare like for like).

```bash
# full test evaluation (writes checkpoints/eval_test.json)
.venv/bin/python -m wm.evaluate --ckpt checkpoints/world_model_final_trainval_step32k.pt
# 5-model ensemble (comma-separated checkpoints); add --reduce 6 to merge its 36 futures into 6
C=checkpoints; .venv/bin/python -m wm.evaluate --ckpt $C/world_model_final_trainval_step32k.pt,$C/world_model_final_trainval_seed1_step32k.pt,$C/world_model_final_trainval_seed2_step32k.pt,$C/world_model_final_trainval_seed4_step32k.pt,$C/world_model_final_k12mix_seed3_step32k.pt --out $C/eval_test_ensemble.json
```

In Python, `wm.ensemble.load_any("a.pt,b.pt,c.pt", reduce=6)` returns an ensemble with the same
interface as a single model.

```python
import numpy as np, torch
from wm.similarity import load_model
from wm.data import Cfg, Sampler, load_matches, set_team_vocab, split_ids
from wm.model import to_torch

model, meta, tvocab = load_model("checkpoints/world_model_final_trainval_step32k.pt")
cfg = Cfg(**meta["cfg"])                       # H=10 past, F=20 future steps at 5 Hz
ms = load_matches(ids=split_ids()[2])          # the 4 test matches
for m in ms:
    m.pvocab = np.array([meta["vocab"].get(str(int(p)), 0) for p in m.pid])
set_team_vocab(ms, tvocab)
for b in Sampler(ms, cfg).fixed_eval():        # the exact scenes used for the test numbers
    with torch.no_grad():
        pred, log_scale, logits = model(to_torch(b))
    # pred [B, 6 modes, 23 agents, 20 steps, 2] metres; agents 0-10 team in possession,
    # 11-21 defending team, 22 ball; logits.softmax(-1) = mode probabilities
    # ground truth: b["fut"] [B, 23, 20, 2]; camera-detected mask: b["fdet"]
    break
```

To compare a model of your own on equal terms, score it on the same scenes
(`Sampler(...).fixed_eval()`: every anchor frame divisible by 10 in the test matches, windows
inside continuous play with an unchanged lineup, 16,654 scenes) with `wm.metrics.Meter`. That
gives player/ball ADE and FDE, the detected-only variant, and best-of-K when you pass K
futures. Coordinates are in metres, rotated so that the team in (last) possession attacks +x.

| file | purpose |
|---|---|
| `wm/preprocess.py` | SkillCorner JSONL -> compact numpy arrays |
| `wm/data.py` | windows, orientation, augmentation, identity vocabularies, split |
| `wm/model.py` | the world model and its loss |
| `wm/train.py` | training loop (bf16 autocast on CPU, EMA option) |
| `wm/baselines.py`, `wm/metrics.py`, `wm/evaluate.py` | baselines and evaluation |
| `wm/rollout.py` | closed-loop simulation |
| `wm/ensemble.py` | deep ensemble (pooled futures, optional merge back to K) |
| `wm/counterfactual.py` | move-a-player interventions |
| `wm/similarity.py`, `wm/sim_figures.py` | player comparison, validation, figures |
| `NOTES.md` | full experiment log |

## References

Alahi et al. 2016 (Social LSTM); Salzmann et al. 2020 (Trajectron++); Ngiam et al. 2021
(Scene Transformer); Yuan et al. 2021 (AgentFormer); Nayakanti et al. 2023 (Wayformer);
Shi et al. 2022 (MTR); Alcorn & Nguyen 2021 (baller2vec / baller2vec++); Felsen et al. 2018
and Yeh et al. 2019 (team-sports trajectory generation); Kim et al. 2023 (ball trajectory
inference from football player tracking). Data: SkillCorner open data (A-League 2024/25).

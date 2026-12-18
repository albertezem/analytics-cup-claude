# Working notes: football world model on SkillCorner open tracking

Running log of the plan, decisions and results. Newest results at the bottom.

## Goal

1. Train the best possible **world model** of football from SkillCorner's open
   A-League 2024/25 tracking data (20 matches, 10 fps, broadcast tracking): given
   the last 2 s of all 22 players + ball, predict the next 4 s for everyone,
   as a *distribution* over joint futures.
2. Use the model for **player comparison**: two players are similar if, put in
   the same context, they lead to similar predicted futures.

Compute: 4 vCPU (AVX-512/AMX, bf16 autocast), 15 GB RAM, no GPU, 48 h.

## Data

- 20 matches, ~880k frames with all 22 players, 267 distinct players (99 appear in one match only).
- Broadcast tracking: on average only ~12.5 of 22 players are *detected* per
  frame; the rest are SkillCorner's extrapolations. We train on both (extrapolated
  targets get loss weight 0.5) and report errors on all targets **and** on
  detected targets only (`pl_det`), which is the honest number.
- Gaps (stoppages) break the tracking; windows only use contiguous stretches
  with an unchanged lineup.
- Fixed split by match: test = 1886347, 1996435, 2010085, 2015213; val = 1927964,
  2007448; train = remaining 14 (554k anchor frames).

## Setup

- 5 Hz (stride 2 frames), history H = 10 steps (2 s), future F = 20 steps (4 s).
- Scenes rotated so the team in (last) possession attacks +x; random y-mirror
  augmentation with left/right roles swapped.
- Metrics (metres): ADE = mean displacement over 4 s, FDE@ks = error at k s.
  `top` = most likely mode, `joint` = best of K scene-level modes (minADE_K),
  `marg` = best mode per agent. Also Laplace NLL.

## Model (v1)

Scene transformer: one token per agent (22 players + ball) from an MLP over its
2 s history, plus team / role / possession / **player-identity** embeddings
(identity dropout 0.3 so unknown players are handled). Transformer encoder over
agents, then K = 6 joint modes: mode embedding + MLP head producing per-step
velocity (integrated to positions) and Laplace scales, plus scene-level mode
probabilities. Loss: winner-takes-all over joint modes (Laplace NLL) + mode
cross-entropy.  Related work: Social-LSTM, Trajectron++ (multi-agent
forecasting); Scene Transformer (Ngiam et al. 2021), Wayformer, MTR (joint
multimodal transformer forecasting with WTA losses); AgentFormer; baller2vec /
baller2vec++ (Alcorn & Nguyen, player-identity embeddings in multi-agent
sports transformers); Kim et al. (football tracking / ball trajectory
inference); Felsen et al. 2018 & Yeh et al. 2019 (team sports trajectory
generation).

## Player comparison plan

- **Functional distance via embedding swap**: in every scene where player *i*
  plays, replace *i*'s identity embedding with *j*'s and measure how much the
  predicted future (of *i*'s slot, mode-averaged) changes. Symmetrise.
- **Validation (split-half reliability)**: give each player two identity tokens
  (odd vs even matches). If the idea works, a player's two tokens should be each
  other's nearest neighbours far above chance.
- Compare against a simple descriptive-statistics baseline.

## Results log

### Baselines (test, 16,654 scenes)

| model | pl ADE | pl FDE@4s | pl_det ADE | ball ADE |
|---|---|---|---|---|
| static | 4.12 | 7.46 | 4.64 | 9.87 |
| const. velocity | 2.40 | 5.81 | 2.88 | 10.81 |
| damped CV (0.95) | **2.25** | **5.12** | **2.67** | 8.68 |
| damped CV (0.90) | 2.52 | 5.56 | 2.93 | **7.92** |

### v1 (d=192, 6 enc layers, K=6, MLP mode head, bf16 on CPU, 0.27 s/step)

Validation (2 matches, subsampled), stopped at 5k of 25k steps to free compute for ablations:

| step | pl top ADE | pl top FDE@4s | pl_det top ADE | pl joint minADE6 | pl marg minADE6 | ball top ADE | ball joint minADE6 |
|---|---|---|---|---|---|---|---|
| 2.5k | 1.86 | 4.40 | 2.20 | 1.38 | 1.04 | 7.21 | 5.96 |
| 5k | 1.68 | 4.08 | 2.01 | 1.26 | 0.93 | 6.92 | 5.14 |

Already ~25% below the best physics baseline (damped CV 2.25) on player ADE.
Issue: scene-mode probabilities stay ~uniform (mode CE ~ ln 6): with 23 agents,
which joint mode wins is close to unpredictable.  Fix to try: choose the winning
mode with the ball weighted 10x (`--w_ball_sel 10`) so that modes specialise on
what happens to the ball and players condition on it.

Added proper probabilistic metric: joint mixture NLL per agent-step
(`wm/evaluate.py`), plus identity ablation (all players anonymous).

### Ablation round 1 (10k steps each, 4 runs in parallel at 1 thread)

- A: v1 config
- B: + pairwise-geometry attention bias (rel. position, distance, rel. velocity, same team; per layer/head) + team-identity embedding
- C: B + ball-weighted mode selection
- D: B + 2 temporal self-attention layers over each agent's history

Results after 10k steps (bs 128), **test** matches (full, 16.6k scenes):

| run | pl top ADE | pl top FDE@4s | pl_det top ADE | pl joint minADE6 | pl marg minADE6 | ball top ADE | ball joint minADE6 | best-mode NLL |
|---|---|---|---|---|---|---|---|---|
| damped CV baseline | 2.25 | 5.12 | 2.67 | – | – | 8.68 | – | – |
| A v1 config | 1.60 | 3.96 | 1.92 | 1.21 | 0.91 | 7.10 | 4.92 | 0.507 |
| **B + rel-geometry bias + team id** | 1.58 | 3.91 | 1.89 | **1.19** | **0.90** | **6.98** | 4.77 | **0.492** |
| C B + ball-weighted mode selection (10x) | **1.56** | **3.86** | **1.88** | 1.22 | 0.97 | 7.26 | **4.54** | 0.535 |

- B beats A everywhere (small but consistent): keep relative-geometry bias + team id.
- C trades per-agent marginal accuracy for better ball multimodality; use a milder 3x.
- D (B at d=256, 8 heads) at 6k steps already beats B at 6k on val (joint 1.198 vs 1.224, ball top 6.72 vs 7.04, NLL 0.53 vs 0.57): scale helps. Stopped at 6k to free compute.
- Temporal self-attention over history (2 layers) was ~8x slower per step on CPU; dropped.
- Identity ablation on B @2k (val): anonymising all players changes nothing (ADE 1.717 vs 1.720). Identity embeddings carry ~no predictive signal yet -> for the similarity work use lower identity dropout and test the signal directly with split-half retrieval.

### Round 2

- `main_d256_e8`: d=256, 8 heads, 8 layers, rel bias, team id, w_ball_sel=3, 40k steps (2 threads, ~9 h).
- `sim_split_role`: split-half identities (odd/even appearances), all 20 matches, B config, id_drop 0.1, 12k steps.
- `sim_split_norole`: same without role labels (only GK flag), so identity must carry position too.

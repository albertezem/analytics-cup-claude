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

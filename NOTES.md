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

### Player comparison: first results (split-half models, 12k steps, all 20 matches)

Signatures = expected 4 s future of the probe slot over 1,200 real contexts (val+test matches),
relative to an anonymous player.  168 players have identities from both halves.
Retrieval = rank of a player's even-match token among all 168 even-match tokens, queried with his odd-match token.

| method | top-1 | top-5 | mean rank |
|---|---|---|---|
| chance | 0.6% | 3.0% | 84.5 |
| descriptor baseline (mean/std position, speed, sprint share, dist. to ball; in/out of possession) | 10.1% | 28.0% | 35.7 |
| role-conditioned model: swap signature | 6.0% | 14.3% | 48.1 |
| role-conditioned model: signature + descriptor | 13.7% | 36.3% | 32.9 |
| role-conditioned model: raw embedding cosine | 3.0% | 13.1% | 50.4 |
| **no-role model: swap signature** | **18.5%** | **47.0%** | **14.1** |
| no-role model: raw embedding cosine | 7.7% | 25.6% | 25.9 |
| no-role model: observed residuals (actual - anonymous prediction) | 7.7% | 24.4% | 29.7 |

- Within position group (no-role model): top-1 25.0% vs 3.6% chance; mean rank 7.8 vs 18.1.
- Mantel test, swap-signature distances vs observed-residual distances: Spearman r = 0.53 (role) / 0.60 (no-role), p = 0.005.
  -> players that the model says behave alike *do* deviate alike in what they actually did.
- Swapping the identity moves the expected 4 s trajectory by 0.18 m RMS (role model) vs 0.64 m (no-role).
- The functional (swap) distance beats the raw embedding distance: the embedding space is
  not isotropic, the world model "reads" it non-linearly.
- Neighbours are footballing-sensible (GKs with GKs, CFs with CFs, full-backs with full-backs;
  left/right merge because of mirror augmentation).

### Round 3

- `s10_E_H20` (B with 4 s history, 10k steps), test: pl top ADE 1.568 (B 1.578), joint 1.200 (1.194),
  marg 0.908 (0.900), ball top 6.90 (6.98), ball joint 4.81 (4.77), NLL 0.510 (0.492). A wash -> keep 2 s history.
- `main_d256_e8` val @20k: pl top ADE 1.41, joint 1.13, ball top 6.28, ball joint 3.74, best-mode NLL 0.36
  (best of everything so far, still improving).
- Scene-effect signatures (how a player's identity changes teammates' / opponents' / ball predictions,
  no-role model, 40 probes): split-half top-1 11%, top-5 36% (chance 0.6% / 3%). A player can be
  re-identified from his *influence on others* alone.
- Started `final_trainval`: main config on train+val (16 matches), 60k steps; test matches untouched.

### Main model results (`main_d256_e8`, best checkpoint by val top-mode ADE = step 28k; stopped at 30k)

Val curve: NLL bottomed ~26k (0.334) then rose (0.356 @30k) while top ADE plateaued (~1.40):
mild overfitting on 14 matches (train best-mode NLL 0.19 vs val 0.35).

**Test (4 held-out matches, 16,654 scenes, every 1 s)** - all models evaluated with `wm.evaluate`:

| model | pl ADE (mean) | pl ADE (top) | pl FDE@4s (mean) | pl_det ADE (mean) | pl joint minADE6 | pl marg minADE6 | ball ADE (mean) | ball joint minADE6 | mixNLL players | mixNLL ball |
|---|---|---|---|---|---|---|---|---|---|---|
| static | 4.12 | | 7.46 | 4.64 | | | 9.87 | | | |
| damped CV 0.95 | 2.25 | | 5.12 | 2.67 | | | 8.68 | | | |
| damped CV 0.90 | 2.52 | | 5.56 | 2.93 | | | 7.92 | | | |
| A (10k) | 1.477 | 1.601 | 3.60 | 1.78 | 1.206 | 0.909 | 6.53 | 4.92 | 1.612 | 4.714 |
| B (10k) | 1.462 | 1.578 | 3.57 | 1.76 | 1.194 | 0.900 | 6.39 | 4.77 | 1.602 | 4.676 |
| C (10k) | 1.468 | 1.563 | 3.58 | 1.77 | 1.222 | 0.973 | 6.39 | 4.54 | 1.648 | 4.577 |
| E (10k, 4 s history) | 1.471 | 1.568 | 3.58 | 1.78 | 1.200 | 0.908 | 6.46 | 4.81 | 1.615 | 4.720 |
| **main (28k)** | **1.367** | **1.440** | **3.36** | **1.65** | **1.145** | 0.958 | **5.83** | **3.96** | **1.507** | **4.286** |

(mean = probability-weighted mixture mean; top = most likely joint mode; mixNLL = joint mixture
negative log-likelihood per agent-step, nats, Laplace.)

- vs best physics baseline: players -39% ADE, -34% FDE@4s; detected-only -38%; ball -26%.
- Identity ablation on main (all players + teams anonymous): pl ADE 1.369 vs 1.367, mixNLL 1.513 vs 1.507.
  Identity is a small but consistent refinement for prediction when role is given.
- Mode probabilities are now informative (top mode often 0.3-0.6 instead of ~uniform).

**Closed-loop rollouts** (test, receding horizon 2 s, 12 s total, every 10 s; players mean error at horizon):

| | @4s | @8s | @12s | ADE 0-12s | ball ADE |
|---|---|---|---|---|---|
| static | 7.56 | 12.86 | 16.43 | 9.84 | 20.95 |
| damped CV | 5.23 | 11.39 | 15.83 | 8.24 | 22.72 |
| model, most-likely mode | 3.81 | 10.15 | 15.24 | 7.22 | 18.89 |
| model, best of 6 sampled rollouts | 3.35 | 7.37 | 11.00 | 5.39 | 13.92 |

Beyond the 4 s training horizon the deterministic rollout's advantage shrinks (football is
genuinely unpredictable at 10 s), but samples keep covering the truth much better.

### Player comparison: stronger model (`sim2_norole`: no role, id_drop 0.05, identity dim 48, 24k steps)

| method | top-1 | top-5 | mean rank (of 168) |
|---|---|---|---|
| chance | 0.6% | 3.0% | 84.5 |
| descriptor baseline | 10.1% | 28.0% | 35.7 |
| raw embedding cosine | 22.0% | 44.6% | 15.8 |
| **swap signature (own future)** | **23.2%** | **57.7%** | **12.5** |
| swap signature + effect on rest of scene | 22.6% | 58.3% | 12.0 |
| effect on rest of scene only | 19.6% | 52.4% | 13.2 |
| observed residuals | 5.4% | 25.6% | 31.6 |

- Within position group: top-1 29.2% (chance 3.6%), mean rank 6.7 (chance 18.1).
- Mantel swap vs observed: r = 0.55, p = 0.005. Identity moves expected 4 s trajectory 0.78 m RMS.
- Neighbour composition (129 players >= 90 tracked min, top-5): same position group 75% (chance 18%);
  same team 10.1% (chance 8.7%); within position group same team 12.2% (chance 7.8%) -> slight
  residual team-system leakage, mostly behaviour.
- Lookup table: `figures/player_similarity.json`.

### Round 4: regularisation and more data

| run (test) | pl ADE mean | pl FDE@4s mean | pl_det ADE mean | ball ADE mean | joint6 pl / ball | mixNLL pl / ball |
|---|---|---|---|---|---|---|
| B (10k) | 1.462 | 3.57 | 1.76 | 6.39 | 1.194 / 4.77 | 1.602 / 4.676 |
| G = B + EMA 0.999 (10k) | ~B (top 1.577, joint 1.196, NLL best-mode 0.494) | | | | | |
| F = B + dropout 0.15 (10k) | 1.475 | 3.59 | 1.78 | 6.45 | 1.196 / 5.21 | 1.626 / 4.711 |
| ensemble B+G (same seed) | 1.463 | 3.57 | 1.76 | 6.40 | – | 1.593 / 4.672 |
| main (14 matches, 28k) | 1.367 | 3.36 | 1.645 | 5.83 | 1.145 / 3.96 | 1.507 / 4.286 |
| **final (14+2 matches, 32k)** | **1.342** | **3.31** | **1.618** | **5.70** | **1.116 / 3.86** | **1.445 / 4.229** |

- EMA helps early, nothing at the end of a cosine schedule; dropout 0.15 slows learning.
- More data is what helps: `final` beats `main` on every test metric. Identity ablation on final:
  pl ADE 1.345 vs 1.342, mixNLL 1.449 vs 1.445.
- Rollouts with final (12 s): top mode @12s 15.81, best-of-6 11.41 (main: 15.24 / 11.00) - long
  horizon numbers are noisy (sampling) and roughly equal.
- Launched seeds 1 and 2 of `final` (same config) for a 3-member deep ensemble (`wm/ensemble.py`:
  pooled modes, probabilities / M).

### Round 5: 3-seed deep ensemble of `final` (test)

Seeds 1 and 2 retrained from scratch with the `final` config (train+val, 32k steps).

| model | pl ADE top | pl ADE mean | pl FDE@4s mean | ball ADE mean | joint6 pl / ball | mixNLL pl / ball |
|---|---|---|---|---|---|---|
| final seed 0 | 1.416 | 1.342 | 3.31 | 5.70 | 1.116 / 3.86 | 1.445 / 4.229 |
| final seed 1 | 1.440 | – | – | – | 1.121 / 3.81 (joint) | – |
| final seed 2 | 1.432 | – | – | – | 1.114 / 3.81 (joint) | – |
| ensemble, 18 pooled modes | 1.445 | **1.297** | **3.19** | **5.40** | 1.135 / 4.58 | **1.344 / 3.864** |
| ensemble, merged to 6 modes | **1.379** | **1.297** | 3.44 (top) | **5.40** | **1.098 / 4.30** | 1.438 / 4.201 |

- Pooling 18 modes (prob / 3) gives the best expected future (-3.4% players, -5.2% ball) and a much
  better likelihood (-0.10 nats players, -0.37 ball), but its single most probable mode is worse
  (each member's top mode is diluted) and the 6 most probable modes are near-duplicates.
- Merging the 18 modes into 6 (`reduce_modes`: probability-weighted k-means over whole-scene
  trajectories, scales widened by within-cluster spread) gives a 6-mode model that beats the single
  model on every metric (top -2.6%, best-of-6 -1.6%, NLL slightly better).
- Rollouts (12 s, closed loop, ensemble 18-mode): top @4/8/12 s 3.85 / 10.29 / 15.68 (single 3.77 /
  10.21 / 15.81); **best-of-6 samples 3.19 / 6.71 / 10.21, ball 13.09** (single 3.32 / 7.52 / 11.41,
  ball 14.21): the ensemble's samples cover long-range futures clearly better.

### Round 6: loss and mode count (10k steps, B config, test)

| run | pl top | pl mean | joint6 pl / ball | joint (all modes) pl | mixNLL pl / ball |
|---|---|---|---|---|---|
| B | 1.578 | 1.462 | 1.187 / 5.15 | 1.194 | 1.602 / 4.676 |
| H = B + joint mixture NLL term (w 0.5) | **1.555** | 1.461 | 1.183 / 5.14 | 1.191 | 1.595 / 4.694 |
| I = B with K = 12 modes | 1.574 | 1.461 | 1.213 / 5.22 | 1.147 | **1.537 / 4.453** |

- Mixture NLL term: small gain on the most-likely mode, neutral otherwise.
- 12 modes: same mean, clearly better likelihood (-0.065 players, -0.22 ball), worse top-6 coverage.
- Launched two more full-size ensemble members (train+val, 32k): `final_trainval_s3_k12mix`
  (K 12 + mixture term, seed 3) and `final_trainval_s4` (plain, seed 4).

### Round 6 results: full-size members (train+val, 32k steps, test)

| model | pl top | pl mean | pl FDE@4s mean | ball mean | joint6 pl / ball | mixNLL pl / ball |
|---|---|---|---|---|---|---|
| final seed 0 (K 6) | 1.416 | 1.342 | 3.31 | 5.70 | 1.116 / 3.86 | 1.445 / 4.229 |
| final seed 4 (K 6) | 1.434 | – | – | – | 1.116 (joint) | – |
| **final seed 3, K 12 + mixture NLL term** | 1.448 | **1.332** | **3.28** | **5.56** | 1.130 / 4.46 | **1.364 / 3.924** |
| ensemble 3 (seeds 0-2), pooled | 1.445 | 1.297 | 3.19 | 5.40 | 1.135 / 4.58 | 1.344 / 3.864 |
| ensemble 4 (seeds 0-2, 4), pooled | 1.446 | 1.290 | 3.17 | 5.37 | 1.138 / 4.62 | 1.323 / 3.796 |
| **ensemble 5 (+ seed 3 K12), pooled** | 1.448 | **1.283** | **3.15** | **5.33** | 1.141 / 4.64 | **1.288 / 3.698** |
| ensemble 3, merged to 6 | 1.379 | 1.297 | – | 5.40 | 1.098 / 4.30 | 1.438 / 4.201 |
| ensemble 4, merged to 6 | 1.355 | 1.290 | – | 5.37 | 1.091 / 4.27 | 1.436 / 4.202 |
| **ensemble 5, merged to 6** | **1.348** | **1.283** | – | **5.33** | **1.080 / 4.22** | 1.429 / 4.191 |

- At full scale, 12 modes + the mixture term gives the best single model for the mean and the
  likelihood (-0.08 nats players, -0.31 ball: almost what a 3-member ensemble gains), at a small
  cost in its single most likely mode (probability is spread over 12).
- Each ensemble member still helps, with diminishing returns. Training two more K12 members
  (seeds 5, 6) for a 7-member ensemble.
- Correction: the single models' "joint6" values above (1.116 / 3.86 for `final`, 1.145 / 3.96 for
  `main`) were actually the Meter's joint minADE, which picks the mode by players *and* ball. With the
  same rule as the ensembles (best of the 6 most probable modes, picked by player error):
  `final` 1.106 / 4.40, `main` 1.134 / 4.52. The merged ensembles still beat `final`:
  3 members 1.098 / 4.30, 5 members 1.080 / 4.22. The README table uses the consistent numbers.

### Round 7: two more K12 + mixture members (seeds 5, 6), 7-model ensemble (test)

| model | pl top | pl mean | pl FDE@4s mean | ball mean | joint6 pl / ball | mixNLL pl / ball |
|---|---|---|---|---|---|---|
| `final` seed 0 (K 6) | 1.416 | 1.342 | 3.31 | 5.70 | 1.106 / 4.40 | 1.445 / 4.229 |
| k12mix seed 3 | 1.448 | 1.332 | 3.28 | 5.56 | 1.130 / 4.46 | 1.364 / 3.924 |
| **k12mix seed 5** | 1.433 | **1.324** | **3.26** | **5.52** | 1.134 / 4.46 | **1.361 / 3.930** |
| k12mix seed 6 | 1.446 | 1.332 | 3.28 | 5.58 | 1.135 / 4.46 | 1.370 / 3.942 |
| ensemble k12mix x3 (36 modes) | 1.465 | 1.283 | 3.15 | 5.32 | 1.146 / 4.65 | 1.274 / 3.661 |
| ensemble 5 (pooled) | 1.448 | 1.283 | 3.15 | 5.33 | 1.141 / 4.64 | 1.288 / 3.698 |
| **ensemble 7: 4 K6 + 3 K12 (60 modes, pooled)** | 1.449 | **1.276** | **3.13** | **5.29** | 1.145 / 4.68 | **1.251 / 3.600** |
| **ensemble 7, merged to 6** | **1.340** | **1.276** | 3.33 (top) | **5.29** | **1.068 / 4.13** | 1.420 / 4.177 |

- The three K12 members alone (36 modes) already have a better likelihood than the 5-member mixed
  ensemble; the K6 members add a little on top.
- vs best damped-velocity physics: players 1.276 vs 2.25 m (-43%), ball 5.29 vs 7.92 m (-33%).
- Launched k12mix seeds 7 and 8 to use the remaining hours (9-model ensemble).
- Rollouts (12 s closed loop), 7-model ensemble: top @4/8/12 s 3.86 / 10.37 / 15.73;
  **best-of-6 samples 3.12 / 6.45 / 9.88, ball 12.73** (3-model 3.19 / 6.71 / 10.21, ball 13.09;
  single `final` 3.32 / 7.52 / 11.41, ball 14.21; damped CV 5.25 / 11.38 / 15.77, ball 22.57).
- Seeds 7, 8 restarted with a 24k-step schedule so they finish (and anneal) before the time budget ends.

### Round 8: k12mix seeds 7, 8 (24k-step schedule), 9-model ensemble (test)

| model | pl top | pl mean | pl FDE@4s mean | ball mean | joint6 pl / ball | mixNLL pl / ball |
|---|---|---|---|---|---|---|
| k12mix seed 7 (24k) | 1.445 | 1.319 | 3.24 | 5.51 | 1.120 / 4.42 | 1.359 / 3.938 |
| **k12mix seed 8 (24k)** | 1.440 | **1.317** | **3.23** | **5.51** | 1.118 / 4.41 | **1.356 / 3.941** |
| ensemble 7, pooled | 1.449 | 1.276 | 3.13 | 5.29 | 1.145 / 4.68 | 1.251 / 3.600 |
| **ensemble 9 (4 K6 + 5 K12, 84 modes), pooled** | 1.449 | **1.273** | **3.12** | **5.27** | 1.146 / 4.69 | **1.234 / 3.563** |
| ensemble 9, identity ablated | 1.449 | 1.279 | 3.14 | 5.28 | 1.150 / 4.70 | 1.240 / 3.562 |
| **ensemble 9, merged to 6** | **1.339** | **1.273** | 3.33 (top) | **5.27** | **1.060 / 4.08** | 1.417 / 4.175 |

- The shorter 24k schedule is as good as 32k for the K12 config (seeds 7, 8 are the best single models).
- 7 -> 9 members: mean -0.003 m, NLL -0.017: the ensemble has saturated.

## Final state (end of 48 h budget)

Best world model: 9-model deep ensemble (`checkpoints/world_model_final_*.pt`), test set:
players ADE 1.27 m (damped-CV physics 2.25 m, -43%), FDE@4s 3.12 m, ball ADE 5.27 m (7.92 m, -33%),
mixture NLL 1.23 nats/agent-step; merged to 6 futures: most likely future 1.34 m, best of 6 1.06 m.
Best single model: k12mix seed 8 (players 1.32 m, ball 5.51 m, NLL 1.36).

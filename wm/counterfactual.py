"""Counterfactual interventions with the world model.

Move one player (shift his whole 2 s history by dx, dy metres) and compare the
model's expected future for every agent with and without the intervention.
Example use: "what if this centre-back had held a line 3 m deeper?"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import Cfg, ROLES, load_matches, make_batch, set_team_vocab, split_ids
from .model import to_torch
from .similarity import load_model
from .viz import C_BALL, C_OPP, C_REF, pitch


@torch.no_grad()
def expected_future(model, b):
    bt = to_torch(b)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred, _, logits = model(bt)
    p = logits.float().softmax(-1)
    return (p[:, :, None, None, None] * pred.float()).sum(1).numpy(), p.numpy()


def intervene(b, agent, dx, dy):
    b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    b2["hist"][:, agent, :, 0] += dx
    b2["hist"][:, agent, :, 1] += dy
    return b2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="figures/counterfactual.png")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dx", type=float, default=-4.0)
    args = ap.parse_args()
    model, meta, tvocab = load_model(args.ckpt)
    cfg = Cfg(**meta["cfg"])
    vocab = meta["vocab"]
    _, _, te = split_ids()
    ms = load_matches(ids=te)
    for m in ms:
        m.pvocab = np.array([vocab.get(str(int(p)), 0) for p in m.pid])
    set_team_vocab(ms, tvocab)
    rng = np.random.default_rng(args.seed)
    # find attacking scenes: ball in the attacking half moving forward, possession known
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6))
    for ax in axes:
        while True:
            m = ms[rng.integers(len(ms))]
            t = rng.choice(m.anchors(cfg))
            b = make_batch(m, np.array([t]), cfg, rng, 0.0)
            ball = b["hist"][0, 22, -1]
            if b["poss_known"][0] and b["ref_has_poss"][0] and ball[0] > 15:
                break
        # defending centre-back closest to the ball
        cb = [a for a in range(11, 22) if ROLES[b["role"][0, a]] in ("LCB", "CB", "RCB")]
        if not cb:
            cb = list(range(12, 22))
        a = min(cb, key=lambda a: np.linalg.norm(b["hist"][0, a, -1] - ball))
        ev0, _ = expected_future(model, b)
        ev1, _ = expected_future(model, intervene(b, a, abs(args.dx), 0.0))
        pitch(ax)
        ax.set_xlim(-5, 55)
        hist = b["hist"][0]
        for i in range(23):
            c = C_BALL if i == 22 else (C_REF if i < 11 else C_OPP)
            ax.scatter(*hist[i, -1], color=c, s=28, zorder=5, edgecolor="white", lw=0.5)
            ax.plot(ev0[0, i, :, 0], ev0[0, i, :, 1], color=c, lw=1.0, alpha=0.5)
            delta = np.linalg.norm(ev1[0, i] - ev0[0, i], axis=-1).max()
            if delta > 0.5 and i != a:
                ax.plot(ev1[0, i, :, 0], ev1[0, i, :, 1], color=c, lw=1.8, ls="--")
        p_moved = hist[a, -1] + np.array([abs(args.dx), 0])
        ax.annotate("", xy=p_moved, xytext=hist[a, -1],
                    arrowprops=dict(arrowstyle="->", color="#f4a259", lw=2))
        ax.plot(ev1[0, a, :, 0], ev1[0, a, :, 1], color="#f4a259", lw=1.8)
        ch = np.linalg.norm(ev1[0] - ev0[0], axis=-1).mean(-1)
        ax.set_title(f"{m.info['home']} v {m.info['away']}: CB {ROLES[b['role'][0, a]]} moved "
                     f"{abs(args.dx):.0f} m deeper\nmean change: attackers {ch[:11].mean():.2f} m, "
                     f"ball {ch[22]:.2f} m", fontsize=8)
    fig.suptitle("Counterfactual: thin = expected future (factual), dashed = expected future after moving "
                 "the orange defender (only agents whose path changes > 0.5 m)", fontsize=9)
    fig.tight_layout()
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)


if __name__ == "__main__":
    main()

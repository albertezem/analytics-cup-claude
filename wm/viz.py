"""Figures: predicted futures for a scene, and error vs horizon."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import Cfg, load_matches, make_batch, set_team_vocab, split_ids
from .model import to_torch
from .similarity import load_model

C_REF, C_OPP, C_BALL = "#d1495b", "#2e86ab", "#222222"


def pitch(ax):
    ax.set_xlim(-55, 55)
    ax.set_ylim(-36, 36)
    ax.set_aspect("equal")
    ax.set_facecolor("#f4f6f0")
    kw = dict(color="#9aa59a", lw=0.8, zorder=0)
    ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], **kw)
    ax.plot([0, 0], [-34, 34], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        ax.plot([s * 52.5, s * 36, s * 36, s * 52.5], [-20.16, -20.16, 20.16, 20.16], **kw)
    ax.set_xticks([])
    ax.set_yticks([])


@torch.no_grad()
def scene_figure(model, b, i, ax, title="", topk=3):
    bt = to_torch({k: v[i:i + 1] for k, v in b.items()})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred, log_s, logits = model(bt)
    pred = pred.float()[0].numpy()
    p = logits.float().softmax(-1)[0].numpy()
    hist, fut = b["hist"][i], b["fut"][i]
    team = b["team"][i]
    pitch(ax)
    order = np.argsort(-p)[:topk]
    for a in range(23):
        c = C_BALL if team[a] == 2 else (C_REF if team[a] == 0 else C_OPP)
        ax.plot(hist[a, :, 0], hist[a, :, 1], color=c, lw=1, alpha=0.5)
        ax.plot(fut[a, :, 0], fut[a, :, 1], color=c, lw=1.2, ls=":", alpha=0.9)
        ax.scatter(hist[a, -1, 0], hist[a, -1, 1], color=c, s=30 if a < 22 else 18, zorder=5,
                   edgecolor="white", lw=0.5)
        for r, k in enumerate(order):
            ax.plot(pred[k, a, :, 0], pred[k, a, :, 1], color=c, lw=1.6 if r == 0 else 0.8,
                    alpha=0.9 if r == 0 else 0.45)
    ax.set_title(title + "  modes: " + ", ".join(f"{p[k]:.2f}" for k in order), fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    model, meta, tvocab = load_model(args.ckpt)
    cfg = Cfg(**meta["cfg"])
    vocab = meta["vocab"]
    _, _, te = split_ids()
    ms = load_matches(ids=te)
    for m in ms:
        m.pvocab = np.array([vocab.get(str(int(p)), 0) for p in m.pid])
    set_team_vocab(ms, tvocab)
    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax in axes.ravel():
        m = ms[rng.integers(len(ms))]
        a = m.anchors(cfg)
        # prefer scenes with a fast-moving ball (more interesting)
        cand = rng.choice(a, 200)
        sp = np.linalg.norm(m.ball[cand + 2, :2] - m.ball[cand, :2], axis=-1)
        t = cand[np.argsort(-sp)[rng.integers(0, 40)]]
        b = make_batch(m, np.array([t]), cfg, rng, 0.0)
        scene_figure(model, b, 0, ax, f"{m.info['home']} v {m.info['away']} f{m.frame[t]}")
    fig.suptitle("Faint = past 2 s, dotted = true next 4 s, solid = model's top-3 joint futures "
                 "(red: team in possession, blue: defending, black: ball)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "scenes.png", dpi=130)
    print("saved", out / "scenes.png")


if __name__ == "__main__":
    main()

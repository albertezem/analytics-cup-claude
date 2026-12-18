"""Error vs prediction horizon: world model vs physics baselines (test matches)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .baselines import predict_cv
from .data import Cfg, Sampler, load_matches, split_ids


def baseline_curves(cfg):
    _, _, te = split_ids()
    s = Sampler(load_matches(ids=te), cfg)
    acc = {"static": np.zeros((2, cfg.F)), "constant velocity": np.zeros((2, cfg.F)),
           "damped velocity": np.zeros((2, cfg.F))}
    n = 0
    for b in s.fixed_eval():
        h, f = b["hist"], b["fut"]
        preds = {"static": np.repeat(h[:, :, -1:], cfg.F, 2), "constant velocity": predict_cv(h, cfg.F, 1),
                 "damped velocity": predict_cv(h, cfg.F, 1, 0.95)}
        for k, p in preds.items():
            e = np.linalg.norm(p - f, axis=-1)
            acc[k][0] += e[:, :22].mean(1).sum(0)
            acc[k][1] += e[:, 22].sum(0)
        n += len(h)
    return {k: v / n for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="eval_test.json from wm.evaluate")
    ap.add_argument("--out", default="figures/horizon.png")
    args = ap.parse_args()
    cfg = Cfg()
    base = baseline_curves(cfg)
    ev = json.loads(Path(args.eval).read_text())["full"]
    t = np.arange(1, cfg.F + 1) / 5
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    styles = {"static": ":", "constant velocity": "--", "damped velocity": "-."}
    for k, v in base.items():
        ax[0].plot(t, v[0], ls=styles[k], color="#888", label=k)
        ax[1].plot(t, v[1], ls=styles[k], color="#888", label=k)
    ax[0].plot(t, ev["horizon"]["players"], color="#1d3557", lw=2, label="world model (most likely mode)")
    ax[1].plot(t, ev["horizon"]["ball"], color="#1d3557", lw=2, label="world model (most likely mode)")
    for a, title in zip(ax, ["Players", "Ball"]):
        a.set_xlabel("seconds ahead")
        a.set_ylabel("mean displacement error (m)")
        a.set_title(title, fontsize=10)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out, dpi=140)
    print("saved", args.out)


if __name__ == "__main__":
    main()

"""Physics baselines: constant position and (damped) constant velocity."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .data import Cfg, Sampler, load_matches, split_ids
from .metrics import Meter, fmt


def predict_cv(hist, F, dt_steps=1, damp=1.0):
    """Constant velocity from the last `dt_steps` history steps; optional per-step damping."""
    v = (hist[:, :, -1] - hist[:, :, -1 - dt_steps]) / dt_steps     # per step
    k = np.arange(1, F + 1)
    if damp != 1.0:
        k = np.cumsum(damp ** np.arange(1, F + 1))
    return hist[:, :, -1:, :] + v[:, :, None, :] * k[None, None, :, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = Cfg()
    tr, va, te = split_ids()
    ids = {"train": tr, "val": va, "test": te}[args.split]
    s = Sampler(load_matches(ids=ids), cfg)
    meters = {n: Meter(cfg.F) for n in ["static", "cv1", "cv2", "cv_damp0.95", "cv_damp0.9"]}
    nb = 0
    for b in s.fixed_eval():
        h, f, d = b["hist"], b["fut"], b["fdet"]
        meters["static"].update(np.repeat(h[:, :, -1:], cfg.F, 2), f, d)
        meters["cv1"].update(predict_cv(h, cfg.F, 1), f, d)
        meters["cv2"].update(predict_cv(h, cfg.F, 2), f, d)
        meters["cv_damp0.95"].update(predict_cv(h, cfg.F, 1, 0.95), f, d)
        meters["cv_damp0.9"].update(predict_cv(h, cfg.F, 1, 0.9), f, d)
        nb += len(h)
    print(f"{args.split}: {nb} scenes")
    out = {}
    for n, m in meters.items():
        r = m.result()
        out[n] = r
        print(f"{n:12s}", fmt(r))
    with open(f"runs/baselines_{args.split}.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

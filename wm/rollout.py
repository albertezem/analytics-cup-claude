"""Closed-loop rollouts: feed the model's own predictions back as history to
simulate beyond the 4 s training horizon, and compare with physics baselines.

Receding horizon: each iteration predicts 4 s, keeps the first `adv` steps,
appends them to the history and repeats.  Mode choice: most likely mode
(deterministic) or sampled from the predicted mode distribution (stochastic,
best-of-N reported as minADE).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import predict_cv
from .data import Cfg, Sampler, load_matches, set_team_vocab, split_ids
from .model import to_torch
from .ensemble import load_any


@torch.no_grad()
def rollout(model, bt, H, total, adv=10, sample=False, gen=None):
    """bt: batch whose 'hist' is [B,A,H,2]. Returns [B,A,total,2]."""
    hist = bt["hist"].clone()
    hdet = bt["hdet"].clone()
    out = []
    n = 0
    while n < total:
        b = dict(bt)
        b["hist"], b["hdet"] = hist[:, :, -H:], hdet[:, :, -H:]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred, _, logits = model(b)
        pred, logits = pred.float(), logits.float()
        if sample:
            k = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0]
        else:
            k = logits.argmax(-1)
        p = pred[torch.arange(len(k)), k][:, :, :adv]                 # [B,A,adv,2]
        out.append(p)
        hist = torch.cat([hist, p], 2)
        hdet = torch.cat([hdet, torch.ones_like(p[..., 0])], 2)
        b["ball_z"] = torch.zeros_like(b["ball_z"])
        n += adv
    return torch.cat(out, 2)[:, :, :total]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seconds", type=int, default=12)
    ap.add_argument("--adv", type=int, default=10)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, meta, tvocab = load_any(args.ckpt)
    cfg0 = Cfg(**meta["cfg"])
    T = args.seconds * 5
    cfg = Cfg(H=cfg0.H, F=T, S=cfg0.S)
    vocab = meta["vocab"]
    _, _, te = split_ids()
    ms = load_matches(ids=te)
    for m in ms:
        m.pvocab = np.array([vocab.get(str(int(p)), 0) for p in m.pid])
    set_team_vocab(ms, tvocab)
    s = Sampler(ms, cfg)
    gen = torch.Generator().manual_seed(0)
    acc = {k: np.zeros((2, T)) for k in ["model_top", "model_minN", "cv_damp0.95", "static"]}
    nsc = 0
    for b in s.fixed_eval(every=args.every):
        bt = to_torch(b)
        fut = b["fut"]
        preds = {"model_top": rollout(model, bt, cfg.H, T, args.adv).numpy(),
                 "cv_damp0.95": predict_cv(b["hist"], T, 1, 0.95),
                 "static": np.repeat(b["hist"][:, :, -1:], T, 2)}
        samp = np.stack([rollout(model, bt, cfg.H, T, args.adv, True, gen).numpy()
                         for _ in range(args.samples)], 1)                 # [B,N,A,T,2]
        e_s = np.linalg.norm(samp - fut[:, None], axis=-1)                   # [B,N,A,T]
        best = e_s[:, :, :22].mean((2, 3)).argmin(1)
        e_best = e_s[np.arange(len(best)), best]
        for k, p in preds.items():
            e = np.linalg.norm(p - fut, axis=-1)
            acc[k][0] += e[:, :22].mean(1).sum(0)
            acc[k][1] += e[:, 22].sum(0)
        acc["model_minN"][0] += e_best[:, :22].mean(1).sum(0)
        acc["model_minN"][1] += e_best[:, 22].sum(0)
        nsc += len(fut)
    res = {k: {"players": (v[0] / nsc).tolist(), "ball": (v[1] / nsc).tolist()} for k, v in acc.items()}
    res["n"] = nsc
    for k, v in res.items():
        if k == "n":
            continue
        pl = np.array(v["players"])
        print(f"{k:12s} players ADE {pl.mean():.2f}  @4s {pl[19]:.2f} @8s {pl[39]:.2f} @{args.seconds}s {pl[-1]:.2f}"
              f" | ball ADE {np.mean(v['ball']):.2f}")
    (Path(args.ckpt.split(",")[0]).parent / ("rollout_test_ens.json" if "," in args.ckpt else "rollout_test.json")).write_text(json.dumps(res))


if __name__ == "__main__":
    main()

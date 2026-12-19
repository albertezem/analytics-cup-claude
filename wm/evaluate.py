"""Full evaluation of a checkpoint on the test (or val) matches.

Reports deterministic (most-likely mode), multimodal (min over K) and proper
probabilistic (mixture NLL) scores, error vs horizon, and an identity ablation
(all players anonymous) to measure what player identity adds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data import Cfg, Sampler, load_matches, set_team_vocab, split_ids
from .metrics import Meter, fmt
from .model import to_torch
from .ensemble import load_any


def mixture_nll(pred, log_s, logits, fut, sel):
    """Joint mixture NLL per agent-step (nats), over agents selected by `sel` [A] bool.

    log p(y) = logsumexp_k [log pi_k + sum_{a,f} log Laplace(y | mu, s)]"""
    lp = -((pred - fut[:, None]).abs() / log_s.exp() + log_s + math.log(2)).sum(-1)  # [B,K,A,F]
    lp = lp[:, :, sel].sum((2, 3))
    lpi = torch.log_softmax(logits, -1)
    n = sel.sum().item() * pred.shape[3]
    return -(torch.logsumexp(lpi + lp, -1) / n)                      # [B]


@torch.no_grad()
def run(model, sampler, F, ablate_id=False, every=10):
    meter = Meter(F)
    meter_ev = Meter(F)
    hz = np.zeros((3, F))
    hz_n = np.zeros((3, F))
    nll_pl, nll_ball, n = 0.0, 0.0, 0
    j6 = [0.0, 0.0]
    sel_pl = torch.zeros(23, dtype=torch.bool)
    sel_pl[:22] = True
    for b in sampler.fixed_eval(every=every):
        bt = to_torch(b)
        pv = torch.zeros_like(bt["pvoc"]) if ablate_id else None
        if ablate_id:
            bt["tvoc"] = torch.zeros_like(bt["tvoc"])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred, log_s, logits = model(bt, pid_override=pv)
        pred, log_s, logits = pred.float(), log_s.float(), logits.float()
        probs = logits.softmax(-1)
        meter.update(pred.numpy(), b["fut"], b["fdet"], probs.numpy())
        ev = (probs[:, :, None, None, None] * pred).sum(1)
        meter_ev.update(ev.numpy(), b["fut"], b["fdet"])
        # best of the 6 most probable joint modes (comparable across ensembles with more modes)
        k6 = probs.topk(min(6, probs.shape[1]), -1).indices                         # [B,6]
        p6 = pred[torch.arange(len(k6))[:, None], k6]                               # [B,6,A,F,2]
        e6 = torch.linalg.norm(p6 - bt["fut"][:, None], dim=-1)                     # [B,6,A,F]
        j = e6[:, :, :22].mean((2, 3)).argmin(1)
        eb = e6[torch.arange(len(j)), j]
        j6[0] += eb[:, :22].mean().item() * len(j)
        j6[1] += eb[:, 22].mean().item() * len(j)
        nll_pl += mixture_nll(pred, log_s, logits, bt["fut"], sel_pl).sum().item()
        nll_ball += mixture_nll(pred, log_s, logits, bt["fut"], ~sel_pl).sum().item()
        n += len(b["t"])
        top = probs.argmax(-1)
        e = torch.linalg.norm(pred[torch.arange(len(top)), top] - bt["fut"], dim=-1).numpy()  # [B,A,F]
        det = b["fdet"][:, :22]
        hz[0] += e[:, :22].mean(1).sum(0)
        hz_n[0] += len(e)
        hz[1] += (e[:, :22] * det).sum((0, 1))
        hz_n[1] += det.sum((0, 1))
        hz[2] += e[:, 22].sum(0)
        hz_n[2] += len(e)
    r = meter.result()
    r.update({k.replace("/top/", "/mean/"): v for k, v in meter_ev.result().items()})
    r["pl/joint6/ADE"] = j6[0] / n
    r["ball/joint6/ADE"] = j6[1] / n
    r["mixNLL_players"] = nll_pl / n
    r["mixNLL_ball"] = nll_ball / n
    r["n"] = n
    r["horizon"] = {"players": (hz[0] / hz_n[0]).tolist(), "players_det": (hz[1] / hz_n[1]).tolist(),
                    "ball": (hz[2] / hz_n[2]).tolist()}
    return r


KEYS = ["pl/top/ADE", "pl/mean/ADE", "pl/top/FDE@4s", "pl/mean/FDE@4s", "pl_det/top/ADE", "pl_det/mean/ADE",
        "ball/mean/ADE", "pl/joint/ADE", "pl/marg/ADE",
        "pl/joint/FDE@4s", "ball/top/ADE", "ball/joint/ADE", "pl/joint6/ADE", "ball/joint6/ADE",
        "mixNLL_players", "mixNLL_ball"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--ablate", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--reduce", type=int, default=0, help="ensembles: merge pooled modes into this many")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, meta, tvocab = load_any(args.ckpt, reduce=args.reduce)
    cfg = Cfg(**meta["cfg"])
    vocab = meta["vocab"]
    tr, va, te = split_ids()
    ids = {"test": te, "val": va}[args.split]
    ms = load_matches(ids=ids)
    for m in ms:
        m.pvocab = np.array([vocab.get(str(int(p)), 0) for p in m.pid])
    set_team_vocab(ms, tvocab)
    s = Sampler(ms, cfg)
    res = {"full": run(model, s, cfg.F, every=args.every)}
    print("full   ", fmt(res["full"], KEYS))
    if args.ablate:
        res["anon"] = run(model, s, cfg.F, ablate_id=True, every=args.every)
        print("anon   ", fmt(res["anon"], KEYS))
    ap_out = getattr(args, "out", "")
    out = Path(ap_out) if ap_out else Path(args.ckpt.split(",")[0]).parent / f"eval_{args.split}.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()

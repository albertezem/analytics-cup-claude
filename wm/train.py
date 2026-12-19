"""Train the multi-agent world model."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import (Cfg, Sampler, build_player_vocab, build_split_vocab, build_team_vocab,
                   load_matches, set_team_vocab, split_ids)
from .metrics import Meter, fmt
from .model import WorldModel, loss_fn, to_torch


AMP = [True]


@torch.no_grad()
def evaluate(model, sampler, max_per_match=None, F=20):
    model.eval()
    m = Meter(F)
    nll_sum, n = 0.0, 0
    for b in sampler.fixed_eval(max_per_match=max_per_match):
        bt = to_torch(b)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=AMP[0]):
            pred, log_s, logits = model(bt)
        pred, log_s, logits = pred.float(), log_s.float(), logits.float()
        _, st = loss_fn(pred, log_s, logits, bt)
        nll_sum += st["nll"] * len(b["t"])
        n += len(b["t"])
        m.update(pred.numpy(), b["fut"], b["fdet"], logits.softmax(-1).numpy())
    model.train()
    r = m.result()
    r["nll"] = nll_sum / max(n, 1)
    r["n"] = n
    return r


KEYS = ["pl/top/ADE", "pl/top/FDE@4s", "pl_det/top/ADE", "pl/joint/ADE", "pl/marg/ADE",
        "pl/joint/FDE@4s", "ball/top/ADE", "ball/joint/ADE", "nll"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wm_v1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc", type=int, default=4)
    ap.add_argument("--dec", type=int, default=2)
    ap.add_argument("--time_layers", type=int, default=0)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--id_drop", type=float, default=0.3)
    ap.add_argument("--w_ext", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--team_id", type=int, default=0)
    ap.add_argument("--rel_bias", type=int, default=0)
    ap.add_argument("--w_ball_sel", type=float, default=1.0)
    ap.add_argument("--w_mix", type=float, default=0.0)
    ap.add_argument("--no_role", type=int, default=0)
    ap.add_argument("--H", type=int, default=10, help="history steps at 5 Hz")
    ap.add_argument("--pdim", type=int, default=32)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights (0 = off)")
    ap.add_argument("--split_half", type=int, default=0, help="identity tokens per (player, odd/even match); trains on ALL matches")
    ap.add_argument("--all_matches", type=int, default=0)
    ap.add_argument("--trainval", type=int, default=0, help="train on train+val (val then in-sample)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    AMP[0] = bool(args.amp)
    torch.manual_seed(args.seed)

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = Cfg(H=args.H)
    tr, va, te = split_ids()
    if args.split_half or args.all_matches:
        tr = tr + va + te
    elif args.trainval:
        tr = tr + va
    train_m = load_matches(ids=tr)
    if args.split_half:
        keys = build_split_vocab(train_m)
        vocab = {f"{p}_{h}": i for (p, h), i in keys.items()}
        bym = {m.mid: m for m in train_m}
        val_m = [bym[i] for i in va]
        test_m = [bym[i] for i in te]
    else:
        vocab = build_player_vocab(train_m)
        for m in train_m:
            m.pvocab = np.array([vocab.get(int(p), 0) for p in m.pid])
        val_m = load_matches(ids=va, player_vocab=vocab)
        test_m = load_matches(ids=te, player_vocab=vocab)
    tvocab = build_team_vocab(train_m)
    set_team_vocab(train_m + val_m + test_m, tvocab)
    s_tr = Sampler(train_m, cfg, seed=args.seed)
    s_va = Sampler(val_m, cfg)
    s_te = Sampler(test_m, cfg)
    print("train anchors", sum(len(a) for a in s_tr.anchors), "players", len(vocab), flush=True)

    model = WorldModel(H=cfg.H, F=cfg.F, d=args.d, heads=args.heads, enc_layers=args.enc,
                       dec_layers=args.dec, K=args.K, n_players=len(vocab),
                       id_drop=args.id_drop, time_layers=args.time_layers,
                       n_teams=len(tvocab) if args.team_id else 0, rel_bias=args.rel_bias, no_role=args.no_role,
                       pdim=args.pdim, drop=args.drop)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ck.get("raw", ck["model"]))
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    ema = None
    if args.ema > 0:
        import copy
        ema = copy.deepcopy(model)
        if args.resume and "raw" in ck:
            ema.load_state_dict(ck["model"])
        for p_ in ema.parameters():
            p_.requires_grad_(False)

    def lr_at(s):
        warm = 500
        if s < warm:
            return args.lr * s / warm
        p = (s - warm) / max(1, args.steps - warm)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    meta = {"args": vars(args), "cfg": cfg.__dict__, "vocab": {str(k): v for k, v in vocab.items()},
            "tvocab": {str(k): v for k, v in tvocab.items()}}
    (out / "meta.json").write_text(json.dumps(meta))
    log = open(out / "log.jsonl", "a")
    best = float("inf")
    t0 = time.time()
    run = {}
    for step in range(start + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b = to_torch(s_tr.sample(args.bs))
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(args.amp)):
            pred, log_s, logits = model(b)
        loss, st = loss_fn(pred.float(), log_s.float(), logits.float(), b, w_ext=args.w_ext,
                           w_ball_sel=args.w_ball_sel, w_mix=args.w_mix)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                dcy = min(args.ema, (1 + step) / (10 + step))
                for pe, p_ in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p_, 1 - dcy)
        for k, v in st.items():
            run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step} {el/60:.1f}min lr {lr_at(step):.2e} " +
                  " ".join(f"{k}={v:.3f}" for k, v in run.items()), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(ema if ema is not None else model, s_va, max_per_match=600, F=cfg.F)
            print(f"VAL step {step}: " + fmt(r, KEYS), flush=True)
            log.write(json.dumps({"step": step, "time": time.time() - t0, "train": run, "val": r}) + "\n")
            log.flush()
            ck = {"model": (ema if ema is not None else model).state_dict(), "opt": opt.state_dict(),
                  "step": step, "meta": meta}
            if ema is not None:
                ck["raw"] = model.state_dict()
            torch.save(ck, out / "last.pt")
            if r["pl/top/ADE"] < best:
                best = r["pl/top/ADE"]
                torch.save(ck, out / "best.pt")

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"])
    rv = evaluate(model, s_va, F=cfg.F)
    rt = evaluate(model, s_te, F=cfg.F)
    print("FINAL VAL: " + fmt(rv, KEYS))
    print("FINAL TEST: " + fmt(rt, KEYS))
    (out / "final.json").write_text(json.dumps({"val": rv, "test": rt, "best_step": ck["step"]}, indent=1))


if __name__ == "__main__":
    main()

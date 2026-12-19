"""Ensemble of world models as one mixture: the K modes of each member are pooled
and their probabilities scaled by 1/M, so the ensemble is itself a K*M-mode model
with the same interface (pred, log_scale, logits)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .similarity import load_model


def reduce_modes(pred, log_s, logits, K, iters=6):
    """Merge N pooled joint modes into K by probability-weighted k-means over whole-scene
    trajectories (init: the K most probable modes). Cluster means are probability-weighted
    averages; Laplace scales grow by the within-cluster spread so the mixture stays calibrated."""
    B, N = logits.shape
    if N <= K:
        return pred, log_s, logits
    w = logits.softmax(-1)                                           # [B,N]
    X = pred.reshape(B, N, -1)                                       # [B,N,D]
    idx = w.topk(K, -1).indices
    C = X[torch.arange(B)[:, None], idx]                             # [B,K,D]
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(-1)                             # [B,N]
        A = torch.nn.functional.one_hot(a, K).float() * w[..., None] # [B,N,K]
        Wk = A.sum(1)                                                # [B,K]
        newC = torch.einsum("bnk,bnd->bkd", A, X) / Wk.clamp_min(1e-9)[..., None]
        C = torch.where((Wk > 0)[..., None], newC, C)
    mu = C.reshape(B, K, *pred.shape[2:])
    dev = (pred[:, :, None] - mu[:, None]).abs()                     # [B,N,K,A,F,2]
    s = torch.einsum("bnk,bnkafc->bkafc", A, log_s.exp()[:, :, None] + dev) / Wk.clamp_min(1e-9)[:, :, None, None, None]
    s = torch.where((Wk > 0)[:, :, None, None, None], s, torch.ones_like(s))
    return mu, s.clamp_min(1e-3).log(), Wk.clamp_min(1e-9).log()


class Ensemble(nn.Module):
    def __init__(self, models, reduce=0):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.reduce = reduce

    def forward(self, b, pid_override=None):
        preds, scales, logits = [], [], []
        for m in self.models:
            p, s, lg = m(b, pid_override=pid_override)
            preds.append(p.float())
            scales.append(s.float())
            logits.append(torch.log_softmax(lg.float(), -1) - math.log(len(self.models)))
        out = torch.cat(preds, 1), torch.cat(scales, 1), torch.cat(logits, 1)
        if not self.reduce:
            return out
        with torch.autocast("cpu", enabled=False):
            return reduce_modes(*out, self.reduce)


def load_any(spec: str, reduce: int = 0):
    """`spec` = one checkpoint path or several separated by commas (same vocabularies)."""
    paths = [p for p in spec.split(",") if p]
    if len(paths) == 1:
        return load_model(paths[0])
    loaded = [load_model(p) for p in paths]
    meta, tvocab = loaded[0][1], loaded[0][2]
    for _, mt, tv in loaded[1:]:
        assert mt["vocab"] == meta["vocab"] and tv == tvocab, "ensemble members need identical vocabularies"
    return Ensemble([m for m, _, _ in loaded], reduce=reduce).eval(), meta, tvocab

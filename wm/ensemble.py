"""Ensemble of world models as one mixture: the K modes of each member are pooled
and their probabilities scaled by 1/M, so the ensemble is itself a K*M-mode model
with the same interface (pred, log_scale, logits)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .similarity import load_model


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, b, pid_override=None):
        preds, scales, logits = [], [], []
        for m in self.models:
            p, s, lg = m(b, pid_override=pid_override)
            preds.append(p.float())
            scales.append(s.float())
            logits.append(torch.log_softmax(lg.float(), -1) - math.log(len(self.models)))
        return torch.cat(preds, 1), torch.cat(scales, 1), torch.cat(logits, 1)


def load_any(spec: str):
    """`spec` = one checkpoint path or several separated by commas (same vocabularies)."""
    paths = [p for p in spec.split(",") if p]
    if len(paths) == 1:
        return load_model(paths[0])
    loaded = [load_model(p) for p in paths]
    meta, tvocab = loaded[0][1], loaded[0][2]
    for _, mt, tv in loaded[1:]:
        assert mt["vocab"] == meta["vocab"] and tv == tvocab, "ensemble members need identical vocabularies"
    return Ensemble([m for m, _, _ in loaded]).eval(), meta, tvocab

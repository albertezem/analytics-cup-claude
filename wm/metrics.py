"""Evaluation metrics for multi-agent trajectory prediction."""
from __future__ import annotations

import numpy as np


class Meter:
    """Accumulates displacement errors.

    Groups: players (all targets), players (detected targets only), ball.
    For multimodal predictions pred has shape [B, K, A, F, 2]; we report
      - joint minADE/minFDE: best single scene-level mode (all agents share mode)
      - marginal minADE/minFDE per agent (best mode chosen per agent)
      - ADE/FDE of the most likely mode (if probs given) else mode 0
    """

    def __init__(self, F):
        self.F = F
        self.s = {}

    def _add(self, key, err_sum, n):
        a = self.s.setdefault(key, [0.0, 0.0])
        a[0] += float(err_sum)
        a[1] += float(n)

    def update(self, pred, fut, fdet, probs=None, horizons=(5, 10, 20)):
        """pred [B,A,F,2] or [B,K,A,F,2]; fut [B,A,F,2]; fdet [B,A,F]."""
        if pred.ndim == 4:
            pred = pred[:, None]
        B, K, A, F, _ = pred.shape
        err = np.linalg.norm(pred - fut[:, None], axis=-1)          # [B,K,A,F]
        top = np.argmax(probs, 1) if probs is not None else np.zeros(B, int)
        e_top = err[np.arange(B), top]                               # [B,A,F]
        # joint best mode by mean player ADE (+ball)
        jsel = err.mean((2, 3)).argmin(1)
        e_joint = err[np.arange(B), jsel]
        # marginal best per agent
        e_marg = err[np.arange(B)[:, None], err.mean(3).argmin(1), np.arange(A)[None]]  # [B,A,F]
        groups = {
            "pl": (slice(0, 22), None),
            "pl_det": (slice(0, 22), fdet[:, :22] > 0.5),
            "ball": (slice(22, 23), None),
        }
        for gname, (sl, m) in groups.items():
            for ename, e in [("top", e_top), ("joint", e_joint), ("marg", e_marg)]:
                if K == 1 and ename != "top":
                    continue
                ee = e[:, sl]
                if m is None:
                    self._add(f"{gname}/{ename}/ADE", ee.sum(), ee.size)
                    for h in horizons:
                        self._add(f"{gname}/{ename}/FDE@{h/5:.0f}s", ee[..., h - 1].sum(), ee[..., h - 1].size)
                else:
                    self._add(f"{gname}/{ename}/ADE", (ee * m).sum(), m.sum())
                    for h in horizons:
                        self._add(f"{gname}/{ename}/FDE@{h/5:.0f}s", (ee[..., h - 1] * m[..., h - 1]).sum(),
                                  m[..., h - 1].sum())

    def add_scalar(self, key, val, n=1):
        self._add(key, val * n, n)

    def result(self):
        return {k: v[0] / max(v[1], 1) for k, v in sorted(self.s.items())}


def fmt(res, keys=None):
    keys = keys or sorted(res)
    return "  ".join(f"{k}={res[k]:.3f}" for k in keys if k in res)

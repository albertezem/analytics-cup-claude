"""Multi-agent transformer world model.

Agents: 22 players + ball.  Each agent's history is encoded into a token; tokens
attend to each other (scene encoder).  A joint multimodal decoder produces K
scene-level futures (every agent shares the mode), each with per-step Laplace
scales and a scene-level mode probability.

Player identity enters through a learned embedding (with identity dropout so
the model also works for unknown players).  Swapping these embeddings is how
we probe player similarity.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .data import ROLES

NORM = torch.tensor([52.5, 34.0])


class MLP(nn.Sequential):
    def __init__(self, i, h, o, n=2, drop=0.0):
        layers = []
        d = i
        for _ in range(n - 1):
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(drop)]
            d = h
        layers += [nn.Linear(d, o)]
        super().__init__(*layers)


class Block(nn.Module):
    def __init__(self, d, heads, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = MLP(d, 4 * d, d, 2, drop)

    def forward(self, x, kv=None, bias=None):
        h = self.n1(x)
        kv = h if kv is None else kv
        if bias is not None:
            bias = bias.to(h.dtype)
        x = x + self.att(h, kv, kv, need_weights=False, attn_mask=bias)[0]
        return x + self.ff(self.n2(x))


class WorldModel(nn.Module):
    def __init__(self, H=10, F=20, d=192, heads=6, enc_layers=4, dec_layers=2, K=6,
                 n_players=1, pdim=32, id_drop=0.3, drop=0.05, time_layers=0, n_teams=0, rel_bias=0, no_role=0):
        super().__init__()
        self.H, self.F, self.K, self.d = H, F, K, d
        self.id_drop = id_drop
        in_step = 6  # x, y, vx, vy, det, z
        self.time_layers = time_layers
        if time_layers:
            self.step_in = nn.Linear(in_step, d)
            self.tpos = nn.Parameter(torch.randn(H, d) * 0.02)
            self.tenc = nn.ModuleList([Block(d, heads, drop) for _ in range(time_layers)])
            self.hist_proj = nn.Linear(d, d)
        else:
            self.hist_mlp = MLP(H * in_step, 2 * d, d, 3, drop)
        self.team_emb = nn.Embedding(3, d)
        self.role_emb = nn.Embedding(len(ROLES), d)
        self.poss_emb = nn.Embedding(2, d)
        self.pid_emb = nn.Embedding(n_players + 1, pdim)
        nn.init.normal_(self.pid_emb.weight, std=0.1)
        self.pid_proj = nn.Linear(pdim, d)
        self.scene_in = nn.Linear(2, d)
        self.no_role = no_role
        self.n_teams = n_teams
        if n_teams:
            self.tid_emb = nn.Embedding(n_teams + 1, d)
            nn.init.normal_(self.tid_emb.weight, std=0.02)
        self.enc = nn.ModuleList([Block(d, heads, drop) for _ in range(enc_layers)])
        self.heads = heads
        self.rel_bias = rel_bias
        if rel_bias:
            # pairwise geometry -> additive attention bias per layer and head
            self.rel_mlp = MLP(7, 64, heads * enc_layers, 2)
        self.mode_emb = nn.Parameter(torch.randn(K, d) * 0.02)
        self.dec = nn.ModuleList([Block(d, heads, drop) for _ in range(dec_layers)])
        self.out = MLP(d, 2 * d, F * 4, 2)
        self.mode_head = MLP(d, d, 1, 2)
        self.norm_out = nn.LayerNorm(d)

    # ------------------------------------------------------------------
    def features(self, b):
        hist = b["hist"] / NORM                                   # [B,A,H,2]
        vel = torch.diff(b["hist"], dim=2, prepend=b["hist"][:, :, :1]) / 2.0
        z = torch.zeros_like(b["hdet"])
        z[:, -1] = b["ball_z"] / 5.0
        return torch.cat([hist, vel, b["hdet"][..., None], z[..., None]], -1)  # [B,A,H,6]

    def encode(self, b, pid_override=None):
        x = self.features(b)
        B, A, H, _ = x.shape
        if self.time_layers:
            t = self.step_in(x).reshape(B * A, H, -1) + self.tpos
            for blk in self.tenc:
                t = blk(t)
            tok = self.hist_proj(t[:, -1]).reshape(B, A, -1)
        else:
            tok = self.hist_mlp(x.reshape(B, A, -1))
        pid = b["pvoc"] if pid_override is None else pid_override
        if self.training and self.id_drop > 0:
            keep = torch.rand(pid.shape, device=pid.device) > self.id_drop
            pid = pid * keep
        pe = self.pid_proj(self.pid_emb(pid)) * (pid > 0)[..., None]
        if self.n_teams:
            tid = b["tvoc"]
            if self.training and self.id_drop > 0:
                tid = tid * (torch.rand(tid.shape, device=tid.device) > self.id_drop / 2)
            pe = pe + self.tid_emb(tid) * (tid > 0)[..., None]
        scene = self.scene_in(torch.stack([b["ref_has_poss"], b["poss_known"]], -1))[:, None]
        role = b["role"]
        if self.no_role:  # keep only goalkeeper vs outfield
            role = torch.where(role == 0, role, torch.full_like(role, len(ROLES) - 1))
        tok = tok + self.team_emb(b["team"]) + self.role_emb(role) + \
            self.poss_emb(b["poss"]) + pe + scene
        bias = None
        if self.rel_bias:
            p = b["hist"][:, :, -1] / 10.0                        # [B,A,2] (10 m units)
            v = (b["hist"][:, :, -1] - b["hist"][:, :, -2]) / 2.0
            dp = p[:, :, None] - p[:, None]                       # [B,A,A,2]
            dv = v[:, :, None] - v[:, None]
            dist = dp.norm(dim=-1, keepdim=True)
            same = (b["team"][:, :, None] == b["team"][:, None]).float()[..., None]
            f = torch.cat([dp, dist, (-dist).exp(), dv, same], -1)  # [B,A,A,7]
            bias = self.rel_mlp(f).float()                        # [B,A,A,heads*L]
            B_, A_ = bias.shape[:2]
            bias = bias.reshape(B_, A_, A_, len(self.enc), self.heads).permute(3, 0, 4, 1, 2)
            bias = bias.reshape(len(self.enc), B_ * self.heads, A_, A_)
        for li, blk in enumerate(self.enc):
            tok = blk(tok, bias=None if bias is None else bias[li])
        return tok                                                # [B,A,d]

    def decode(self, tok):
        B, A, d = tok.shape
        K = self.K
        q = tok[:, None] + self.mode_emb[None, :, None]           # [B,K,A,d]
        q = q.reshape(B * K, A, d)
        for blk in self.dec:
            q = blk(q)
        q = self.norm_out(q)
        o = self.out(q).float().reshape(B, K, A, self.F, 4)
        mu = o[..., :2] * 2.0                                      # metres, offsets per step
        mu = torch.cumsum(mu, dim=3)                               # integrate velocities
        log_s = o[..., 2:].clamp(-4, 4) + 0.5
        logits = self.mode_head(q.reshape(B, K, A, d).mean(2)).float().reshape(B, K)
        return mu, log_s, logits

    def forward(self, b, pid_override=None):
        tok = self.encode(b, pid_override)
        mu, log_s, logits = self.decode(tok)
        last = b["hist"][:, :, -1:, :][:, None]                    # [B,1,A,1,2]
        return mu + last, log_s, logits


def loss_fn(pred, log_s, logits, b, w_ext=0.5, w_ball=1.0, w_ball_sel=1.0, w_mix=0.0):
    """Joint winner-takes-all Laplace NLL + mode classification (+ optional full joint
    mixture NLL, which trains all modes and the mode probabilities as one distribution)."""
    fut = b["fut"][:, None]                                        # [B,1,A,F,2]
    w = b["fdet"] + w_ext * (1 - b["fdet"])                        # [B,A,F]
    w = w.clone()
    w[:, -1] *= w_ball
    err = (pred - fut).abs()                                       # [B,K,A,F,2]
    nll = (err / log_s.exp() + log_s).sum(-1)                      # [B,K,A,F]
    l2 = torch.linalg.norm(pred - fut, dim=-1)                     # [B,K,A,F]
    scene_err = (l2 * w[:, None]).sum((2, 3))                      # [B,K]
    if w_ball_sel != 1.0:   # emphasise the ball when choosing the winning mode
        wsel = w.clone()
        wsel[:, -1] *= w_ball_sel
        k = (l2 * wsel[:, None]).sum((2, 3)).argmin(1)
    else:
        k = scene_err.argmin(1)
    bi = torch.arange(len(k))
    nll_k = (nll[bi, k] * w).sum((1, 2)) / w.sum((1, 2))
    ce = Fn.cross_entropy(logits, k)
    loss = nll_k.mean() + 0.5 * ce
    st = {"nll": nll_k.mean().item(), "ce": ce.item(),
          "minade": (scene_err.min(1).values / w.sum((1, 2))).mean().item()}
    if w_mix > 0:
        ll = -(nll * w[:, None]).sum((2, 3))                           # [B,K] weighted joint log-lik
        mix = -torch.logsumexp(torch.log_softmax(logits, -1) + ll, -1) / w.sum((1, 2))
        loss = loss + w_mix * mix.mean()
        st["mix"] = mix.mean().item()
    return loss, st


def to_torch(b, device="cpu"):
    out = {}
    for k, v in b.items():
        t = torch.as_tensor(v)
        if t.dtype == torch.float64:
            t = t.float()
        out[k] = t.to(device)
    return out

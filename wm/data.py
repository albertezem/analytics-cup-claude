"""Window sampling and scene canonicalisation for the world model.

A *scene* is a window of frames around an anchor frame t:
    history: frames t - (H-1)*S ... t      (H steps, stride S frames)
    future:  frames t + S ... t + F*S      (F steps)
with the 22 on-pitch players + the ball as agents.

Scenes are rotated (180 deg) so that the *reference team* (team in possession,
or last team in possession) attacks towards +x.  Optional mirror augmentation
flips y and swaps left/right roles.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROLES = ["GK", "LB", "LCB", "CB", "RCB", "RB", "LWB", "RWB", "LDM", "DM", "RDM",
         "LM", "CM", "RM", "AM", "LW", "RW", "LF", "CF", "RF", "SUB", "UNK"]
ROLE2IDX = {r: i for i, r in enumerate(ROLES)}
MIRROR_ROLE = {"LB": "RB", "LCB": "RCB", "LWB": "RWB", "LDM": "RDM", "LM": "RM",
               "LW": "RW", "LF": "RF"}
MIRROR_ROLE.update({v: k for k, v in list(MIRROR_ROLE.items())})
MIRROR_IDX = np.array([ROLE2IDX[MIRROR_ROLE.get(r, r)] for r in ROLES])

# default split (fixed, by match id)
TEST = ["1886347", "1996435", "2010085", "2015213"]
VAL = ["1927964", "2007448"]

HALF_L, HALF_W = 52.5, 34.0


@dataclass
class Cfg:
    H: int = 10      # history steps (incl. current)
    F: int = 20      # future steps
    S: int = 2       # stride in frames (10 fps -> 5 Hz)


class Match:
    def __init__(self, path: Path, player_vocab: dict | None = None):
        d = np.load(path)
        self.info = json.loads(path.with_suffix(".json").read_text())
        self.mid = str(self.info["match_id"])
        self.pos = d["pos"]
        self.det = d["det"]
        self.ball = d["ball"]
        self.ball_det = d["ball_det"]
        self.poss = d["poss"].astype(np.int64)
        self.poss_pl = d["poss_pl"].astype(np.int64)
        self.frame = d["frame"]
        self.period = d["period"]
        r = self.info["roster"]
        self.team = np.array(r["team"])
        self.role = np.array([ROLE2IDX.get(x, ROLE2IDX["UNK"]) for x in r["role"]])
        self.pid = np.array(r["id"])
        self.pvocab = (np.array([player_vocab.get(p, 0) for p in r["id"]])
                       if player_vocab is not None else np.zeros(len(r["id"]), int))
        self.tvocab = np.zeros(len(r["id"]), int)
        # home attacking direction per period: +1 if left_to_right
        sides = self.info["home_team_side"]
        self.home_dir = {1: 1 if sides[0] == "left_to_right" else -1,
                         2: 1 if sides[1] == "left_to_right" else -1}
        # last known possession team (forward filled)
        lp = self.poss.copy()
        for i in range(1, len(lp)):
            if lp[i] < 0:
                lp[i] = lp[i - 1]
        self.last_poss = lp

    def anchors(self, cfg: Cfg) -> np.ndarray:
        """Anchor indices t whose full window is contiguous with constant lineup."""
        span_lo, span_hi = (cfg.H - 1) * cfg.S, cfg.F * cfg.S
        fr = self.frame
        n = len(fr)
        idx = np.arange(span_lo, n - span_hi)
        ok = (fr[idx + span_hi] - fr[idx - span_lo]) == span_lo + span_hi
        on = ~np.isnan(self.pos[..., 0])
        # same 22 players on pitch at both ends of the window
        ok &= (on[idx - span_lo] == on[idx + span_hi]).all(1)
        ok &= (self.period[idx - span_lo] == self.period[idx + span_hi])
        return idx[ok]


def load_matches(root="data/processed", ids=None, player_vocab=None):
    paths = sorted(Path(root).glob("*.npz"))
    if ids is not None:
        paths = [p for p in paths if p.stem in set(ids)]
    return [Match(p, player_vocab) for p in paths]


def split_ids(root="data/processed"):
    allids = sorted(p.stem for p in Path(root).glob("*.npz"))
    train = [m for m in allids if m not in TEST and m not in VAL]
    return train, VAL, TEST


def build_player_vocab(matches) -> dict:
    """Map player id -> index (0 reserved for 'unknown')."""
    ids = sorted({int(p) for m in matches for p in m.pid})
    return {p: i + 1 for i, p in enumerate(ids)}


def played_frames(m) -> dict:
    on = ~np.isnan(m.pos[..., 0])
    return {int(p): int(n) for p, n in zip(m.pid, on.sum(0))}


def build_split_vocab(matches, min_frames=3000):
    """Split-half identities: token (player, half) where half alternates over the
    player's matches (sorted by match id).  Returns per-match arrays and the key list."""
    pm = {}
    for m in sorted(matches, key=lambda m: m.mid):
        for p, n in played_frames(m).items():
            if n >= min_frames:
                pm.setdefault(p, []).append(m.mid)
    keys = {}
    assign = {}
    for p, mids in sorted(pm.items()):
        for r, mid in enumerate(mids):
            k = (p, r % 2)
            if k not in keys:
                keys[k] = len(keys) + 1
            assign[(mid, p)] = keys[k]
    for m in matches:
        m.pvocab = np.array([assign.get((m.mid, int(p)), 0) for p in m.pid])
    return keys


def build_team_vocab(matches) -> dict:
    ids = sorted({m.info[k] for m in matches for k in ("home_team_id", "away_team_id")})
    return {t: i + 1 for i, t in enumerate(ids)}


def set_team_vocab(matches, tvocab):
    for m in matches:
        m.tvocab = np.array([tvocab.get(t, 0) for t in m.info["roster"]["team_id"]])


def make_batch(m: Match, ts: np.ndarray, cfg: Cfg, rng=None, mirror_p=0.0):
    """Build a batch of scenes from match m at anchor indices ts.

    Returns dict of numpy arrays, agents = 22 players (ref team first) + ball.
      hist   [B, A, H, 2]   positions (canonical, metres)
      fut    [B, A, F, 2]   future positions
      hdet   [B, A, H]      detection flags history
      fdet   [B, A, F]      detection flags future
      ball_z [B, H]
      team   [B, A]         0 ref team, 1 opponent, 2 ball
      role   [B, A]
      pvoc   [B, A]         player vocab index (0 for ball/unknown)
      gk     [B, A]
      poss   [B, A]         1 if agent is player in possession at t
      ref_has_poss [B]      1 if ref team in possession at t (known), else 0
    """
    B = len(ts)
    H, F, S = cfg.H, cfg.F, cfg.S
    hidx = ts[:, None] + S * np.arange(-(H - 1), 1)[None]          # [B,H]
    fidx = ts[:, None] + S * np.arange(1, F + 1)[None]             # [B,F]
    on = ~np.isnan(m.pos[ts, :, 0])                                 # [B,P]

    out = {k: [] for k in ["hist", "fut", "hdet", "fdet", "team", "role", "pvoc",
                           "poss", "pidx"]}
    ref_team = m.last_poss[ts].copy()
    if rng is None:
        rng = np.random.default_rng(0)
    unk = ref_team < 0
    ref_team[unk] = rng.integers(0, 2, unk.sum())
    sign = np.empty(B)
    for b in range(B):
        t = ts[b]
        # direction ref team attacks in raw coords
        home_dir = m.home_dir[int(m.period[t])]
        dir_ref = home_dir if ref_team[b] == 0 else -home_dir
        sign[b] = dir_ref
        pl_ref = np.where(on[b] & (m.team == ref_team[b]))[0]
        pl_opp = np.where(on[b] & (m.team != ref_team[b]))[0]
        # order by role for stability
        pl = np.concatenate([pl_ref[np.argsort(m.role[pl_ref], kind="stable")],
                             pl_opp[np.argsort(m.role[pl_opp], kind="stable")]])
        assert len(pl) == 22, len(pl)
        out["pidx"].append(pl)
    pl = np.stack(out["pidx"])                                       # [B,22]
    bi = np.arange(B)[:, None]
    hist_p = m.pos[hidx[:, :, None], pl[:, None, :]]                 # [B,H,22,2]
    fut_p = m.pos[fidx[:, :, None], pl[:, None, :]]
    hdet_p = m.det[hidx[:, :, None], pl[:, None, :]]
    fdet_p = m.det[fidx[:, :, None], pl[:, None, :]]
    hist_b = m.ball[hidx][:, :, None, :2]
    fut_b = m.ball[fidx][:, :, None, :2]
    hist = np.concatenate([hist_p, hist_b], 2).transpose(0, 2, 1, 3)  # [B,A,H,2]
    fut = np.concatenate([fut_p, fut_b], 2).transpose(0, 2, 1, 3)
    hdet = np.concatenate([hdet_p, m.ball_det[hidx][:, :, None]], 2).transpose(0, 2, 1)
    fdet = np.concatenate([fdet_p, m.ball_det[fidx][:, :, None]], 2).transpose(0, 2, 1)
    s = sign[:, None, None, None]
    hist = hist * s
    fut = fut * s
    ball_z = m.ball[hidx][:, :, 2]
    team = np.concatenate([(m.team[pl] != ref_team[:, None]).astype(int),
                           np.full((B, 1), 2)], 1)
    role = np.concatenate([m.role[pl], np.full((B, 1), ROLE2IDX["UNK"])], 1)
    pvoc = np.concatenate([m.pvocab[pl], np.zeros((B, 1), int)], 1)
    tvoc = np.concatenate([m.tvocab[pl], np.zeros((B, 1), int)], 1)
    gk = np.concatenate([(m.role[pl] == ROLE2IDX["GK"]).astype(int), np.zeros((B, 1), int)], 1)
    pp = m.poss_pl[ts]
    poss = np.concatenate([(pl == pp[:, None]).astype(int), np.zeros((B, 1), int)], 1)
    ref_has_poss = (m.poss[ts] == ref_team).astype(np.float32)
    poss_known = (m.poss[ts] >= 0).astype(np.float32)

    if mirror_p > 0:
        flip = rng.random(B) < mirror_p
        hist[flip, ..., 1] *= -1
        fut[flip, ..., 1] *= -1
        role[flip] = MIRROR_IDX[role[flip]]

    return {
        "hist": hist.astype(np.float32), "fut": fut.astype(np.float32),
        "hdet": hdet.astype(np.float32), "fdet": fdet.astype(np.float32),
        "ball_z": np.nan_to_num(ball_z).astype(np.float32),
        "team": team, "role": role, "pvoc": pvoc, "tvoc": tvoc, "gk": gk, "poss": poss,
        "ref_has_poss": ref_has_poss, "poss_known": poss_known,
        "match": np.full(B, int(m.mid)), "t": ts, "pidx": pl,
    }


class Sampler:
    """Random scene sampler across a set of matches."""

    def __init__(self, matches, cfg: Cfg, seed=0):
        self.matches = matches
        self.cfg = cfg
        self.anchors = [m.anchors(cfg) for m in matches]
        self.w = np.array([len(a) for a in self.anchors], float)
        self.w /= self.w.sum()
        self.rng = np.random.default_rng(seed)

    def sample(self, B, mirror_p=0.5):
        mi = self.rng.choice(len(self.matches), p=self.w)
        a = self.anchors[mi]
        ts = np.sort(self.rng.choice(a, B))
        return make_batch(self.matches[mi], ts, self.cfg, self.rng, mirror_p)

    def fixed_eval(self, every=10, max_per_match=None):
        """Deterministic evaluation batches: anchors every `every` frames."""
        rng = np.random.default_rng(123)
        for m, a in zip(self.matches, self.anchors):
            sel = a[(m.frame[a] % every) == 0]
            if max_per_match:
                sel = sel[:: max(1, len(sel) // max_per_match)]
            for i in range(0, len(sel), 256):
                yield make_batch(m, sel[i:i + 256], self.cfg, rng, 0.0)

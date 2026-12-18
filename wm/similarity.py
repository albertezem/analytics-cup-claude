"""Player comparison by counterfactual identity swaps in the world model.

Idea: if two players are similar, then placed in the same context they should
lead to similar futures.  We take a fixed *probe set* of real contexts (scene +
one outfield slot), insert each player's identity embedding into that slot and
record the model's expected future for the slot (and for the rest of the scene).
A player's *behavioural signature* is that response, relative to the response
for an anonymous player.  Distances between signatures define similarity.

Validation (split-half model): each player has two identity tokens learned
from disjoint sets of matches (odd / even appearances).  If signatures capture
stable, player-specific behaviour, the two tokens of the same player should be
mutual nearest neighbours far above chance.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from .data import (Cfg, ROLES, ROLE2IDX, load_matches, make_batch, set_team_vocab,
                   split_ids)
from .model import WorldModel, to_torch


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, weights_only=False)
    meta = ck["meta"]
    a = meta["args"]
    tvocab = {int(k): v for k, v in meta.get("tvocab", {}).items()}
    model = WorldModel(H=meta["cfg"]["H"], F=meta["cfg"]["F"], d=a["d"], heads=a["heads"],
                       enc_layers=a["enc"], dec_layers=a["dec"], K=a["K"],
                       n_players=len(meta["vocab"]), id_drop=a["id_drop"],
                       time_layers=a.get("time_layers", 0),
                       n_teams=len(tvocab) if a.get("team_id") else 0,
                       rel_bias=a.get("rel_bias", 0), no_role=a.get("no_role", 0),
                       pdim=a.get("pdim", 32))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, meta, tvocab


def build_probes(matches, cfg, n_probes, seed=0):
    """Return list of (match, anchor indices, slot indices) chunks."""
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n_probes / len(matches)))
    probes = []
    for m in matches:
        a = m.anchors(cfg)
        ts = np.sort(rng.choice(a, per, replace=False))
        b = make_batch(m, ts, cfg, np.random.default_rng(seed), 0.0)
        # random outfield slot (not GK) per scene
        slots = np.array([rng.choice(np.where(b["gk"][i, :22] == 0)[0]) for i in range(len(ts))])
        probes.append((b, slots))
    return probes


@torch.no_grad()
def signature(model, probes, token, amp=True):
    """Expected future of the probe slot (and full scene) with `token` inserted."""
    own, scene = [], []
    for b, slots in probes:
        bt = to_torch(b)
        pv = bt["pvoc"].clone()
        bi = torch.arange(len(slots))
        pv[bi, torch.as_tensor(slots)] = token
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            pred, _, logits = model(bt, pid_override=pv)
        p = logits.float().softmax(-1)                               # [B,K]
        ev = (p[:, :, None, None, None] * pred.float()).sum(1)       # [B,A,F,2]
        own.append(ev[bi, torch.as_tensor(slots)].numpy())          # [B,F,2]
        # summary of the rest of the scene: mean of teammates, opponents, ball
        team = bt["team"]
        st = team[bi, torch.as_tensor(slots)][:, None]                # slot's team
        mask_t = (team == st).float()
        mask_t[bi, torch.as_tensor(slots)] = 0
        mask_o = ((team != st) & (team < 2)).float()
        e = ev.numpy()
        mt = (e * mask_t.numpy()[..., None, None]).sum(1) / mask_t.sum(1).numpy()[:, None, None]
        mo = (e * mask_o.numpy()[..., None, None]).sum(1) / mask_o.sum(1).numpy()[:, None, None]
        scene.append(np.stack([mt, mo, e[:, 22]], 1))                # [B,3,F,2]
    return np.concatenate(own), np.concatenate(scene)


def player_table(matches):
    """Most common role + team + name per player id."""
    roles, names, teams, frames = collections.defaultdict(collections.Counter), {}, {}, collections.Counter()
    for m in matches:
        on = (~np.isnan(m.pos[..., 0])).sum(0)
        r = m.info["roster"]
        for i, pid in enumerate(r["id"]):
            if on[i] == 0:
                continue
            roles[pid][r["role"][i]] += int(on[i])
            names[pid] = r["name"][i]
            teams[pid] = m.info["home"] if r["team"][i] == 0 else m.info["away"]
            frames[pid] += int(on[i])
    return {pid: {"name": names[pid], "team": teams[pid], "role": roles[pid].most_common(1)[0][0],
                  "minutes": frames[pid] / 600} for pid in names}


GROUP = {"GK": "GK", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
         "LCB": "CB", "CB": "CB", "RCB": "CB",
         "LDM": "MF", "DM": "MF", "RDM": "MF", "LM": "W", "RM": "W", "CM": "MF", "AM": "MF",
         "LW": "W", "RW": "W", "LF": "FW", "CF": "FW", "RF": "FW", "SUB": "SUB"}


def descriptor_signatures(matches, keys_by_match, cfg):
    """Baseline: hand-crafted per-token stats in the canonical frame."""
    acc = collections.defaultdict(list)
    for m in matches:
        a = m.anchors(cfg)[::10]
        b = make_batch(m, a, cfg, np.random.default_rng(0), 0.0)
        pos = b["hist"][:, :22, -1]                                  # [B,22,2]
        vel = (b["hist"][:, :22, -1] - b["hist"][:, :22, -2]) * 5
        ball = b["hist"][:, 22, -1]
        dball = np.linalg.norm(pos - ball[:, None], axis=-1)
        inposs = b["ref_has_poss"][:, None] == (b["team"][:, :22] == 0)
        for slot in range(22):
            pidx = b["pidx"][:, slot]
            for pi in np.unique(pidx):
                key = keys_by_match.get((m.mid, int(m.pid[pi])))
                if key is None:
                    continue
                s = pidx == pi
                sp = np.linalg.norm(vel[s, slot], axis=-1)
                ip = inposs[s, slot]
                feat = []
                for msk in (ip, ~ip):
                    if msk.sum() < 5:
                        msk = np.ones_like(msk)
                    p = pos[s, slot][msk]
                    feat += [p[:, 0].mean(), np.abs(p[:, 1]).mean(), p[:, 0].std(), p[:, 1].std(),
                             sp[msk].mean(), (sp[msk] > 5.5).mean(), dball[s, slot][msk].mean()]
                acc[key].append((s.sum(), np.array(feat)))
    out = {}
    for k, v in acc.items():
        w = np.array([x[0] for x in v], float)
        out[k] = (np.stack([x[1] for x in v]) * w[:, None]).sum(0) / w.sum()
    return out


@torch.no_grad()
def observed_signatures(model, matches, cfg, every=20, min_scenes=100):
    """Per identity token: mean of (actual future - model's prediction for an
    anonymous player in the same slot), split by in/out of possession.
    This measures how the player *actually* deviates from a generic player in
    the contexts he really faced (no counterfactual)."""
    F = cfg.F
    acc = collections.defaultdict(lambda: np.zeros((2, F, 2)))
    cnt = collections.defaultdict(lambda: np.zeros(2))
    for m in matches:
        a = m.anchors(cfg)
        a = a[(m.frame[a] % every) == 0]
        for i in range(0, len(a), 256):
            b = make_batch(m, a[i:i + 256], cfg, np.random.default_rng(0), 0.0)
            bt = to_torch(b)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                pred, _, logits = model(bt, pid_override=torch.zeros_like(bt["pvoc"]))
            p = logits.float().softmax(-1)
            ev = (p[:, :, None, None, None] * pred.float()).sum(1).numpy()  # [B,A,F,2]
            res = b["fut"][:, :22] - ev[:, :22]
            inposs = (b["team"][:, :22] == 0)
            for slot in range(22):
                tok = b["pvoc"][:, slot]
                for tkn in np.unique(tok):
                    if tkn == 0:
                        continue
                    sel = tok == tkn
                    for h in (0, 1):
                        ss = sel & (inposs[:, slot] == (h == 0))
                        acc[int(tkn)][h] += res[ss, slot].sum(0)
                        cnt[int(tkn)][h] += ss.sum()
    out = {}
    for k in acc:
        if cnt[k].min() >= min_scenes / 2:
            out[k] = (acc[k] / cnt[k][:, None, None]).reshape(-1)
    return out


def mantel(D1, D2, n_perm=999, seed=0):
    """Spearman correlation between two distance matrices + permutation p-value."""
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(D1), 1)
    r = spearmanr(D1[iu], D2[iu]).statistic
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        pi = rng.permutation(len(D1))
        if spearmanr(D1[iu], D2[np.ix_(pi, pi)][iu]).statistic >= r:
            cnt += 1
    return {"spearman_r": float(r), "p_value": (cnt + 1) / (n_perm + 1), "n_tokens": len(D1)}


def retrieval(D, a_idx, b_idx):
    """For each A token find the rank of its own B token among all B tokens."""
    sub = D[np.ix_(a_idx, b_idx)]
    ranks = []
    for i in range(len(a_idx)):
        order = np.argsort(sub[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
    ranks = np.array(ranks)
    n = len(b_idx)
    return {"n": n, "top1": float((ranks == 1).mean()), "top5": float((ranks <= 5).mean()),
            "mean_rank": float(ranks.mean()), "median_rank": float(np.median(ranks)),
            "chance_top1": 1 / n, "chance_top5": 5 / n, "chance_mean_rank": (n + 1) / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--probes", type=int, default=1200)
    ap.add_argument("--out", default="")
    ap.add_argument("--probe_matches", default="valtest")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip_observed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, meta, tvocab = load_model(args.ckpt)
    cfg = Cfg(**meta["cfg"])
    out = Path(args.out or Path(args.ckpt).parent / "similarity")
    out.mkdir(parents=True, exist_ok=True)
    tr, va, te = split_ids()
    allm = load_matches(ids=tr + va + te)
    set_team_vocab(allm, tvocab)
    split = "_" in next(iter(meta["vocab"]))
    vocab = meta["vocab"]
    if split:
        from .data import build_split_vocab
        keys_split = build_split_vocab(allm)
        assert all(vocab[f"{p}_{h}"] == v for (p, h), v in keys_split.items())
    else:
        for m in allm:
            m.pvocab = np.array([vocab.get(str(int(p)), 0) for p in m.pid])
    ptab = player_table(allm)

    probe_m = [m for m in allm if m.mid in (va + te if args.probe_matches == "valtest" else tr + va + te)]
    probes = build_probes(probe_m, cfg, args.probes)
    base_own, base_scene = signature(model, probes, 0)

    tokens = sorted(vocab.items(), key=lambda kv: kv[1])
    sig_own, sig_scene, meta_rows = [], [], []
    for key, idx in tokens:
        pid = int(key.split("_")[0])
        if pid not in ptab:
            continue
        o, s = signature(model, probes, idx)
        sig_own.append((o - base_own).reshape(-1))
        sig_scene.append((s - base_scene).reshape(-1))
        meta_rows.append({"key": key, "pid": pid, **ptab[pid]})
    S = np.stack(sig_own)                                            # [N, P*F*2]
    # distance: RMS difference of expected trajectories (metres)
    sq = (S ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * S @ S.T, 0) / (S.shape[1] / 2))
    np.save(out / "signatures.npy", S.astype(np.float32))
    Sc = np.stack(sig_scene)
    np.save(out / "scene_signatures.npy", Sc.astype(np.float32))
    # combined: own response + (down-weighted) effect on the rest of the scene
    S2 = np.concatenate([S, Sc], 1)
    sq2 = (S2 ** 2).sum(1)
    D2 = np.sqrt(np.maximum(sq2[:, None] + sq2[None] - 2 * S2 @ S2.T, 0) / (S2.shape[1] / 2))
    np.save(out / "dist.npy", D.astype(np.float32))
    (out / "tokens.json").write_text(json.dumps(meta_rows))
    # how much identity moves predictions (signature norm, metres RMS)
    norms = np.sqrt((S ** 2).mean(1) * 2)
    res = {"n_tokens": len(meta_rows), "probes": int(sum(len(s) for _, s in probes)),
           "identity_effect_rms_m": {"mean": float(norms.mean()), "p90": float(np.percentile(norms, 90))}}

    if split:
        keys = [r["key"] for r in meta_rows]
        k2i = {k: i for i, k in enumerate(keys)}
        pids = sorted({r["pid"] for r in meta_rows if f"{r['pid']}_0" in k2i and f"{r['pid']}_1" in k2i})
        a_idx = [k2i[f"{p}_0"] for p in pids]
        b_idx = [k2i[f"{p}_1"] for p in pids]
        res["split_half_signature"] = retrieval(D, a_idx, b_idx)
        res["split_half_signature_with_scene"] = retrieval(D2, a_idx, b_idx)
        Dsc = D2 * 0
        sqc = (Sc ** 2).sum(1)
        Dsc = np.sqrt(np.maximum(sqc[:, None] + sqc[None] - 2 * Sc @ Sc.T, 0))
        res["split_half_scene_only"] = retrieval(Dsc, a_idx, b_idx)
        # raw embedding cosine distance
        E = model.pid_emb.weight.detach().numpy()
        tok_idx = [vocab[k] for k in keys]
        En = E[tok_idx] / np.linalg.norm(E[tok_idx], axis=1, keepdims=True)
        res["split_half_embedding_cos"] = retrieval(1 - En @ En.T, a_idx, b_idx)
        # descriptor baseline
        kbm = {}
        for m in allm:
            for i, p in enumerate(m.pid):
                if m.pvocab[i] > 0:
                    inv = m.pvocab[i]
                    kbm[(m.mid, int(p))] = inv
        desc = descriptor_signatures(allm, kbm, cfg)
        X = np.stack([desc[vocab[f"{p}_{h}"]] if vocab[f"{p}_{h}"] in desc else np.zeros(14)
                      for p in pids for h in (0, 1)])
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        Xa, Xb = X[0::2], X[1::2]
        Dd = np.linalg.norm(np.concatenate([Xa, Xb])[:, None] - np.concatenate([Xa, Xb])[None], axis=-1)
        n = len(pids)
        res["split_half_descriptor"] = retrieval(Dd, list(range(n)), list(range(n, 2 * n)))
        # combined
        Ds = D[np.ix_(a_idx + b_idx, a_idx + b_idx)]
        z = lambda M: (M - M.mean()) / M.std()
        res["split_half_signature+descriptor"] = retrieval(z(Ds) + z(Dd), list(range(n)), list(range(n, 2 * n)))
        # within position group
        grp = [GROUP.get(ptab[p]["role"], "SUB") for p in pids]
        same = np.array([[g1 == g2 for g2 in grp] for g1 in grp])
        Dg = np.where(same, Ds[:n, n:], np.inf)
        ranks = [int(np.where(np.argsort(Dg[i]) == i)[0][0]) + 1 for i in range(n)]
        res["split_half_signature_within_group"] = {
            "top1": float(np.mean(np.array(ranks) == 1)),
            "chance_top1": float(np.mean([1 / same[i].sum() for i in range(n)])),
            "mean_rank": float(np.mean(ranks)),
            "chance_mean_rank": float(np.mean([(same[i].sum() + 1) / 2 for i in range(n)]))}
    # observed residual signatures (what players actually did vs anonymous prediction)
    obs = {} if args.skip_observed else observed_signatures(model, allm, cfg)
    keys = [r["key"] for r in meta_rows]
    have = [i for i, k in enumerate(keys) if vocab[k] in obs]
    if not have:
        (out / "results.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    O = np.stack([obs[vocab[keys[i]]] for i in have])
    Do = np.linalg.norm(O[:, None] - O[None], axis=-1)
    res["mantel_swap_vs_observed"] = mantel(D[np.ix_(have, have)], Do, n_perm=199)
    if split:
        h2 = {keys[i]: j for j, i in enumerate(have)}
        pp = [p for p in pids if f"{p}_0" in h2 and f"{p}_1" in h2]
        res["split_half_observed_residual"] = retrieval(Do, [h2[f"{p}_0"] for p in pp],
                                                        [h2[f"{p}_1"] for p in pp])
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    # nearest neighbours listing (non-split tokens or half 0 vs all)
    lines = []
    order = np.argsort(-np.array([r["minutes"] for r in meta_rows]))
    for i in order[:60]:
        nn = [j for j in np.argsort(D[i]) if meta_rows[j]["pid"] != meta_rows[i]["pid"]][:5]
        r = meta_rows[i]
        lines.append(f"{r['name']} ({r['team']}, {r['role']}, {r['minutes']:.0f}') -> " +
                     ", ".join(f"{meta_rows[j]['name']} ({meta_rows[j]['team']}, {meta_rows[j]['role']}, {D[i, j]:.2f})" for j in nn))
    (out / "neighbours.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

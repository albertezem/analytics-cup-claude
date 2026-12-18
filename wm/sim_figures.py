"""Figures and lookup table for the player-similarity analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .similarity import GROUP

GCOL = {"GK": "#6c757d", "CB": "#1d3557", "FB": "#457b9d", "MF": "#2a9d8f", "W": "#e9c46a",
        "FW": "#e76f51", "SUB": "#bbbbbb"}


def player_level(sim_dir):
    """Average the two split-half signatures of each player -> one signature per player."""
    S = np.load(sim_dir / "signatures.npy")
    rows = json.loads((sim_dir / "tokens.json").read_text())
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["pid"], []).append(i)
    pids = sorted(by)
    P = np.stack([S[by[p]].mean(0) for p in pids])
    meta = [rows[by[p][0]] for p in pids]
    return P, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/sim_split_role", "runs/sim_split_norole"])
    ap.add_argument("--labels", nargs="+", default=["world model (role given)", "world model (no role)"])
    ap.add_argument("--map_run", default="runs/sim_split_norole")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--min_minutes", type=float, default=150)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # ---- retrieval comparison -------------------------------------------------
    res = [json.loads((Path(r) / "similarity" / "results.json").read_text()) for r in args.runs]
    bars = [("chance", res[0]["split_half_signature"]["chance_top1"], res[0]["split_half_signature"]["chance_top5"]),
            ("descriptive stats", res[0]["split_half_descriptor"]["top1"], res[0]["split_half_descriptor"]["top5"])]
    for lab, r in zip(args.labels, res):
        bars.append((f"embedding cosine\n{lab}", r["split_half_embedding_cos"]["top1"], r["split_half_embedding_cos"]["top5"]))
        bars.append((f"swap signature\n{lab}", r["split_half_signature"]["top1"], r["split_half_signature"]["top5"]))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(bars))
    ax[0].barh(y + 0.2, [b[2] * 100 for b in bars], 0.4, color="#a8dadc", label="top-5")
    ax[0].barh(y - 0.2, [b[1] * 100 for b in bars], 0.4, color="#1d3557", label="top-1")
    ax[0].set_yticks(y, [b[0] for b in bars], fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("% of players whose other-half identity is retrieved")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(f"Split-half re-identification ({res[0]['split_half_signature']['n']} players)", fontsize=10)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False)

    # ---- 2D map ------------------------------------------------------------------
    P, meta = player_level(Path(args.map_run) / "similarity")
    keep = [i for i, m in enumerate(meta) if m["minutes"] >= args.min_minutes]
    P, meta = P[keep], [meta[i] for i in keep]
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    Z = PCA(30, random_state=0).fit_transform(P)
    Z = TSNE(2, perplexity=20, random_state=0, init="pca").fit_transform(Z)
    grp = [GROUP.get(m["role"], "SUB") for m in meta]
    for g, c in GCOL.items():
        sel = [i for i, x in enumerate(grp) if x == g]
        if sel:
            ax[1].scatter(Z[sel, 0], Z[sel, 1], s=22, color=c, label=g, edgecolor="white", lw=0.4)
    top = np.argsort([-m["minutes"] for m in meta])[:28]
    for i in top:
        ax[1].annotate(meta[i]["name"], Z[i], fontsize=6, alpha=0.8, xytext=(2, 2), textcoords="offset points")
    ax[1].legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    ax[1].set_title(f"Players by counterfactual behaviour signature (t-SNE, >= {args.min_minutes:.0f} min)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "similarity.png", dpi=140)
    print("saved", out / "similarity.png")

    # ---- lookup table ---------------------------------------------------------------
    P, meta = player_level(Path(args.map_run) / "similarity")
    sq = (P ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * P @ P.T, 0) / (P.shape[1] / 2))
    rows = []
    for i in np.argsort([-m["minutes"] for m in meta]):
        nn = [j for j in np.argsort(D[i]) if j != i][:5]
        rows.append({"player": meta[i]["name"], "team": meta[i]["team"], "role": meta[i]["role"],
                     "minutes": round(meta[i]["minutes"]),
                     "most_similar": [{"player": meta[j]["name"], "team": meta[j]["team"], "role": meta[j]["role"],
                                       "distance_m": round(float(D[i, j]), 3)} for j in nn]})
    (out / "player_similarity.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print("saved", out / "player_similarity.json", len(rows), "players")


if __name__ == "__main__":
    main()

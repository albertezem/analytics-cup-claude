"""Convert SkillCorner open-data matches into compact numpy arrays.

For each match we store, at the native 10 fps, only frames that belong to a
period and contain the 22 on-pitch players:

    pos      [T, P, 2]  float32  player x, y in metres (NaN when not on pitch)
    det      [T, P]     bool     player was detected by the camera (vs extrapolated)
    ball     [T, 3]     float32  ball x, y, z (NaN when unknown)
    ball_det [T]        bool
    poss     [T]        int8     team in possession: 0 home, 1 away, -1 unknown
    poss_pl  [T]        int16    index of player in possession, -1 if none
    frame    [T]        int32    original frame id
    period   [T]        int8
    roster   P players: id, team (0 home / 1 away), role acronym, position group, name

Coordinates are SkillCorner's: origin at centre spot, x along the pitch length.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import orjson


def process_match(match_dir: Path, out_dir: Path) -> dict:
    mid = match_dir.name
    meta = json.loads((match_dir / f"{mid}_match.json").read_text())
    home_id = meta["home_team"]["id"]
    players = meta["players"]
    pid2idx = {p["id"]: i for i, p in enumerate(players)}
    P = len(players)

    rows_pos, rows_det, rows_ball, rows_bdet = [], [], [], []
    rows_poss, rows_ppl, rows_frame, rows_period = [], [], [], []
    with open(match_dir / f"{mid}_tracking_extrapolated.jsonl", "rb") as f:
        for line in f:
            d = orjson.loads(line)
            if d["period"] is None or len(d["player_data"]) < 22:
                continue
            pos = np.full((P, 2), np.nan, np.float32)
            det = np.zeros(P, bool)
            for p in d["player_data"]:
                i = pid2idx[p["player_id"]]
                pos[i] = (p["x"], p["y"])
                det[i] = bool(p["is_detected"])
            b = d["ball_data"]
            ball = np.array(
                [np.nan if b[k] is None else b[k] for k in ("x", "y", "z")], np.float32
            )
            g = d["possession"]["group"]
            pl = d["possession"]["player_id"]
            rows_pos.append(pos)
            rows_det.append(det)
            rows_ball.append(ball)
            rows_bdet.append(bool(b["is_detected"]))
            rows_poss.append({"home team": 0, "away team": 1}.get(g, -1))
            rows_ppl.append(pid2idx.get(pl, -1) if pl is not None else -1)
            rows_frame.append(d["frame"])
            rows_period.append(d["period"])

    roster = {
        "id": [p["id"] for p in players],
        "team": [0 if p["team_id"] == home_id else 1 for p in players],
        "role": [p["player_role"]["acronym"] for p in players],
        "group": [p["player_role"]["position_group"] for p in players],
        "name": [p["short_name"] for p in players],
        "team_id": [p["team_id"] for p in players],
    }
    info = {
        "match_id": int(mid),
        "home": meta["home_team"]["short_name"],
        "away": meta["away_team"]["short_name"],
        "home_team_id": home_id,
        "away_team_id": meta["away_team"]["id"],
        "home_team_side": meta["home_team_side"],
        "pitch_length": meta["pitch_length"],
        "pitch_width": meta["pitch_width"],
        "date": meta["date_time"],
        "roster": roster,
    }
    np.savez_compressed(
        out_dir / f"{mid}.npz",
        pos=np.stack(rows_pos),
        det=np.stack(rows_det),
        ball=np.stack(rows_ball),
        ball_det=np.array(rows_bdet),
        poss=np.array(rows_poss, np.int8),
        poss_pl=np.array(rows_ppl, np.int16),
        frame=np.array(rows_frame, np.int32),
        period=np.array(rows_period, np.int8),
    )
    (out_dir / f"{mid}.json").write_text(json.dumps(info))
    T = len(rows_frame)
    det_rate = float(np.stack(rows_det).sum(1).mean())
    return {"match": mid, "frames": T, "players": P, "mean_detected": round(det_rate, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor

    dirs = sorted(p for p in Path(args.raw).iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(process_match, dirs, [out] * len(dirs)):
            print(r, flush=True)


if __name__ == "__main__":
    main()

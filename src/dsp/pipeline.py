import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import ConvexHull

from .loading import orient_to_team

FPS = 10
MAX_FILL = 20  # frames (2 s): short "nobody in possession" holes inside a spell are filled
BASE = "https://github.com/SkillCorner/opendata/raw/refs/heads/master/data/matches"
META = "https://raw.githubusercontent.com/SkillCorner/opendata/refs/heads/master/data/matches"
MATCHES_JSON = "https://raw.githubusercontent.com/SkillCorner/opendata/refs/heads/master/data/matches.json"
TARGET = ["fast counter", "wing-driven", "slow build-up"]
THRESHOLDS = dict(min_s=3, counter_start_x=0, counter_early_speed=3.0, counter_max_s=20,
                  wing_share=0.5, build_min_s=15)


def list_match_ids():
    r = requests.get(MATCHES_JSON, timeout=60)
    r.raise_for_status()
    return [m["id"] for m in r.json()]


def _cached(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_match(match_id, data_dir="data"):
    """Download (once, cached) and return (tracking merged with players, match metadata).
    Coordinates are oriented so the HOME team always attacks left to right."""
    d = Path(data_dir) / str(match_id)
    trk = _cached(f"{BASE}/{match_id}/{match_id}_tracking_extrapolated.jsonl", d / "tracking.jsonl")
    met = _cached(f"{META}/{match_id}/{match_id}_match.json", d / "match.json")
    match = json.loads(met.read_text())

    raw = pd.read_json(trk, lines=True)
    tr = pd.json_normalize(raw.to_dict("records"), "player_data",
                           ["frame", "timestamp", "period", "possession", "ball_data"])
    tr["possession_group"] = tr["possession"].apply(lambda v: v.get("group"))
    tr[["ball_x", "ball_y", "ball_z", "is_detected_ball"]] = pd.json_normalize(tr.ball_data)
    tr = tr.drop(columns=["possession", "ball_data", "timestamp"])

    players = pd.json_normalize(match, record_path="players", max_level=2)
    players = players[~(players.start_time.isna() & players.end_time.isna())]
    home_id = match["home_team"]["id"]
    players["is_home"] = players.team_id == home_id
    players["team_name"] = np.where(players.is_home, match["home_team"]["name"], match["away_team"]["name"])

    data = tr.merge(
        players[["id", "number", "team_id", "team_name", "is_home", "player_role.acronym"]],
        left_on="player_id", right_on="id", how="left")
    data = data.dropna(subset=["team_name"]).copy()
    data = orient_to_team(data, match["home_team_side"], focus_is_home=True)
    return data, match


def build_spells(data, T=THRESHOLDS):
    """Possession spells (never across frame gaps), in attacking-left-to-right coordinates,
    each labelled with an attack type that does NOT depend on its outcome."""
    f = (data.drop_duplicates("frame")
             [["frame", "period", "possession_group", "ball_x", "ball_y", "is_detected_ball"]]
             .sort_values("frame").reset_index(drop=True))
    f["seg"] = ((f.frame.diff() != 1) | (f.period.diff() != 0)).cumsum()
    f["poss"] = f.groupby("seg")["possession_group"].transform(lambda s: s.ffill(limit=MAX_FILL))
    f["spell"] = ((f.poss != f.poss.shift()) | (f.seg != f.seg.shift())).cumsum()
    f = f[f.poss.notna()].copy()

    sign = np.where(f.poss == "home team", 1, -1)
    f["bx"] = f.ball_x * sign
    f["by"] = f.ball_y * sign
    f["in_box"] = (f.bx >= 36) & (f.by.abs() <= 20.16)
    f["wide"] = f.by.abs() > 20
    f["k"] = f.groupby("spell").cumcount()

    spells = f.groupby("spell").agg(
        team=("poss", "first"), period=("period", "first"), seg=("seg", "first"),
        start_frame=("frame", "first"), end_frame=("frame", "last"), n_frames=("frame", "size"),
        start_x=("bx", "first"), end_x=("bx", "last"), max_x=("bx", "max"),
        wide_share=("wide", "mean"), reached_box=("in_box", "any"),
    ).reset_index()
    spells["duration_s"] = spells.n_frames / FPS
    spells["net_speed"] = (spells.end_x - spells.start_x) / spells.duration_s
    spells["final_third"] = spells.max_x >= 17.5

    prev = spells.shift()
    spells["after_turnover"] = ((prev.team != spells.team) & (prev.seg == spells.seg) &
                                ((spells.start_frame - prev.end_frame) <= 30))

    early = (f[f.k <= 49].groupby("spell").agg(early_end_x=("bx", "last"), early_k=("k", "max")))
    spells = spells.merge(early, on="spell", how="left")
    spells["early_speed"] = (spells.early_end_x - spells.start_x) / (spells.early_k.clip(lower=1) / FPS)

    def classify(r):
        if r.duration_s < T["min_s"]:
            return "too short"
        if (r.after_turnover and r.start_x <= T["counter_start_x"]
                and r.early_speed >= T["counter_early_speed"] and r.duration_s <= T["counter_max_s"]):
            return "fast counter"
        if r.wide_share >= T["wing_share"]:
            return "wing-driven"
        if r.duration_s >= T["build_min_s"]:
            return "slow build-up"
        return "circulation"

    spells["attack_type"] = spells.apply(classify, axis=1)
    return f, spells


def _frame_metrics(g):
    xs, ys = g.xd.to_numpy(), g.yd.to_numpy()
    bx, by = g.bxd.iloc[0], g.byd.iloc[0]
    try:
        hull = ConvexHull(np.c_[xs, ys]).volume
    except Exception:
        hull = np.nan
    dist = np.hypot(xs - bx, ys - by)
    return pd.Series({
        "block_height": xs.mean() + 52.5,
        "line_height": np.sort(xs)[:4].mean() + 52.5,
        "depth": xs.max() - xs.min(),
        "width": ys.max() - ys.min(),
        "hull_area": hull,
        "behind_ball": int((xs < bx).sum()),
        "nearest_def": dist.min(),
        "n_within_10m": int((dist <= 10).sum()),
        "det_share": g.is_detected.mean(),
    })


def add_structure_metrics(data, f, spells):
    """Defending team's shape (outfield players, defenders' own-goal view) per target spell."""
    sp = spells.loc[spells.attack_type.isin(TARGET), ["spell"]]
    ff = f.merge(sp, on="spell")[["frame", "spell", "poss", "bx", "by"]].dropna(subset=["bx", "by"])
    d = (data[["frame", "is_home", "x", "y", "is_detected", "player_role.acronym"]]
         .merge(ff, on="frame"))
    d = d[d.is_home != (d.poss == "home team")].copy()
    d = d[d["player_role.acronym"] != "GK"]
    if d.empty:
        return spells
    sgn = np.where(d.poss == "home team", 1, -1)
    d["xd"], d["yd"] = -sgn * d.x, -sgn * d.y
    d["bxd"], d["byd"] = -d.bx, -d.by

    fm = d.groupby("frame").apply(_frame_metrics).reset_index()
    m = ff[["frame", "spell"]].merge(fm, on="frame")
    cols = ["block_height", "line_height", "depth", "width", "hull_area",
            "behind_ball", "nearest_def", "n_within_10m", "det_share"]
    mean_by = m.groupby("spell")[cols].mean().add_suffix("_mean")
    start_by = (m.sort_values("frame").groupby("spell")
                 [["behind_ball", "line_height", "block_height"]].first().add_suffix("_start"))
    return spells.merge(mean_by, on="spell", how="left").merge(start_by, on="spell", how="left")


def process_match(match_id, data_dir="data"):
    data, match = load_match(match_id, data_dir)
    f, spells = build_spells(data)
    spells = add_structure_metrics(data, f, spells)
    spells.insert(0, "match_id", match_id)
    home, away = match["home_team"]["name"], match["away_team"]["name"]
    spells["att_team"] = np.where(spells.team == "home team", home, away)
    spells["def_team"] = np.where(spells.team == "home team", away, home)
    return spells

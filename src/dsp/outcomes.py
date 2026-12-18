import numpy as np
import pandas as pd

from . import pipeline as pl

WINDOW = 10            # frames (1 s) before the ball enters the final third
FINAL_THIRD_X = 17.5
COLS = ["block_height", "line_height", "depth", "width", "hull_area",
        "behind_ball", "nearest_def", "n_within_10m", "det_share"]


def add_entry_metrics(data, f, spells):
    """Defensive shape in the 1 s BEFORE the ball first enters the final third.
    Measured before any box entry, so it cannot be contaminated by the outcome."""
    tgt = spells.loc[spells.attack_type.isin(pl.TARGET) & spells.final_third, ["spell"]]
    ff = f.merge(tgt, on="spell")
    entry = (ff[ff.bx >= FINAL_THIRD_X].groupby("spell")["k"].min()
               .reset_index(name="entry_k"))
    ff = ff.merge(entry, on="spell")
    ff = ff[(ff.k <= ff.entry_k) & (ff.k >= ff.entry_k - WINDOW)]
    ff = ff.dropna(subset=["bx", "by"])[["frame", "spell", "poss", "bx", "by"]]

    d = data[["frame", "is_home", "x", "y", "is_detected", "player_role.acronym"]].merge(ff, on="frame")
    d = d[d.is_home != (d.poss == "home team")].copy()
    d = d[d["player_role.acronym"] != "GK"]
    if d.empty:
        return spells
    sgn = np.where(d.poss == "home team", 1, -1)
    d["xd"], d["yd"] = -sgn * d.x, -sgn * d.y
    d["bxd"], d["byd"] = -d.bx, -d.by

    fm = d.groupby("frame").apply(pl._frame_metrics).reset_index()
    m = ff[["frame", "spell"]].merge(fm, on="frame")
    out = m.groupby("spell")[COLS].mean().add_suffix("_entry").reset_index()
    return spells.merge(out, on="spell", how="left")


def analysis_table(match_id, data_dir="data"):
    data, match = pl.load_match(match_id, data_dir)
    f, spells = pl.build_spells(data)
    spells = pl.add_structure_metrics(data, f, spells)
    spells = add_entry_metrics(data, f, spells)
    spells.insert(0, "match_id", match_id)
    home, away = match["home_team"]["name"], match["away_team"]["name"]
    spells["att_team"] = np.where(spells.team == "home team", home, away)
    spells["def_team"] = np.where(spells.team == "home team", away, home)
    return spells

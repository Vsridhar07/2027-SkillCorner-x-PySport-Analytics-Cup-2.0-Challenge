import numpy as np
import pandas as pd

from . import pipeline as pl
from . import outcomes as oc

METRICS = {
    "line_height_entry":  "Defensive line height (m from own goal)",
    "block_height_entry": "Block height (m from own goal)",
    "depth_entry":        "Depth, front to back (m)",
    "width_entry":        "Width (m)",
    "hull_area_entry":    "Compactness: hull area (m²)",
    "behind_ball_entry":  "Outfield players goal-side of ball",
    "nearest_def_entry":  "Nearest defender to ball (m)",
}


def match_table(match_id, data_dir="data"):
    """One row per possession spell: attack type, outcome and defensive shape metrics."""
    data, match = pl.load_match(match_id, data_dir)
    f, spells = pl.build_spells(data)
    spells = pl.add_structure_metrics(data, f, spells)
    spells = oc.add_entry_metrics(data, f, spells)
    e = (f[f.bx >= oc.FINAL_THIRD_X].sort_values("frame")
           .groupby("spell")[["by"]].first().rename(columns={"by": "entry_y"}).reset_index())
    spells = spells.merge(e, on="spell", how="left")
    spells.insert(0, "match_id", match_id)
    home, away = match["home_team"]["name"], match["away_team"]["name"]
    spells["att_team"] = np.where(spells.team == "home team", home, away)
    spells["def_team"] = np.where(spells.team == "home team", away, home)
    return spells


def build_table(match_ids, data_dir="data", verbose=True):
    tables = []
    for mid in match_ids:
        if verbose:
            print("processing", mid, flush=True)
        tables.append(match_table(mid, data_dir))
    return pd.concat(tables, ignore_index=True)


def final_third_attacks(table):
    """Target attack types that reached the final third (the analysis population)."""
    d = table[table.attack_type.isin(pl.TARGET) & table.final_third].copy()
    d["reached_box"] = d.reached_box.astype(bool)
    return d


def median_table(df):
    d = df.copy()
    d["outcome"] = np.where(d.reached_box, "reached box", "stopped")
    cols = ["line_height_entry", "block_height_entry", "width_entry",
            "depth_entry", "nearest_def_entry"]
    return d.groupby(["attack_type", "outcome"])[cols].median().round(1)


def _dstat(T):
    na, sa, qa, nb, sb, qb = T
    if na < 2 or nb < 2:
        return np.nan
    ma, mb = sa / na, sb / nb
    va, vb = (qa - na * ma**2) / (na - 1), (qb - nb * mb**2) / (nb - 1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return (ma - mb) / sp          # stopped minus reached-box, in pooled SDs


def effect_sizes(df, B=2000, seed=0):
    """Standardised difference (stopped minus reached box) with a 95% bootstrap CI.
    The bootstrap resamples whole matches, because spells within a match are not independent."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["outcome"] = df.reached_box.astype(int)
    rows = []
    for t in pl.TARGET:
        dt = df[df.attack_type == t]
        mids = sorted(dt.match_id.unique())
        for col, label in METRICS.items():
            sub = dt.dropna(subset=[col])
            S = np.zeros((len(mids), 6))
            for i, mid in enumerate(mids):
                s = sub[sub.match_id == mid]
                a = s.loc[s.outcome == 0, col].to_numpy()
                b = s.loc[s.outcome == 1, col].to_numpy()
                S[i] = [len(a), a.sum(), (a**2).sum(), len(b), b.sum(), (b**2).sum()]
            est = _dstat(S.sum(0))
            boots = [_dstat(np.bincount(rng.integers(0, len(mids), len(mids)),
                                        minlength=len(mids)) @ S) for _ in range(B)]
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            rows.append(dict(attack_type=t, metric=label, d=est, lo=lo, hi=hi,
                             n_stopped=int(S[:, 0].sum()), n_reached=int(S[:, 3].sum())))
    return pd.DataFrame(rows)


def regression(df):
    """Logistic regression of 'reached the box' on shape metrics, adjusting for the ball's
    lateral position and the half; standard errors clustered by match.
    Odds ratios are per 1 SD. Below 1 = larger value goes with lower odds of reaching the box."""
    import statsmodels.formula.api as smf
    d = df.copy()
    d["box"] = d.reached_box.astype(int)
    d["abs_entry_y"] = d.entry_y.abs()
    vars_ = ["line_height_entry", "width_entry", "depth_entry", "nearest_def_entry",
             "behind_ball_entry", "abs_entry_y"]
    d = d.dropna(subset=vars_)
    for v in vars_:
        d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std()
    zc = [v + "_z" for v in vars_]
    rows = []
    for t in [None] + pl.TARGET:
        sub = d if t is None else d[d.attack_type == t]
        form = "box ~ " + " + ".join(zc) + " + C(period)" + (" + C(attack_type)" if t is None else "")
        m = smf.logit(form, sub).fit(disp=0, cov_type="cluster", cov_kwds={"groups": sub.match_id})
        ci = m.conf_int()
        for c in zc:
            rows.append(dict(group=t or "all", term=c.replace("_entry_z", "").replace("_z", ""),
                             odds_ratio=np.exp(m.params[c]), lo=np.exp(ci.loc[c, 0]),
                             hi=np.exp(ci.loc[c, 1]), p=m.pvalues[c], n=len(sub)))
    return pd.DataFrame(rows)

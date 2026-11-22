import numpy as np


def team_direction(period, focus_is_home, home_team_side):
    """Direction the focus team attacks in a period.
    home_team_side comes from match.json: [first-half side, second-half side] of the home team."""
    home_dir = home_team_side[0] if period == 1 else home_team_side[1]
    if focus_is_home:
        return home_dir
    return "right_to_left" if home_dir == "left_to_right" else "left_to_right"


def orient_to_team(df, home_team_side, focus_is_home):
    """Flip x/y of all players AND the ball so the focus team always attacks left to right."""
    out = df.copy()
    flip_by_period = {
        p: team_direction(p, focus_is_home, home_team_side) == "right_to_left"
        for p in out["period"].unique()
    }
    flip = out["period"].map(flip_by_period).to_numpy()
    for col in ["x", "y", "ball_x", "ball_y"]:
        if col in out.columns:
            out[col] = np.where(flip, -out[col], out[col])
    return out

import numpy as np
import pandas as pd
import pytest

from dsp import pipeline as pl
from dsp.loading import orient_to_team


def toy(frames, poss="home team", period=1):
    n = len(frames)
    return pd.DataFrame({"frame": list(frames), "period": period, "possession_group": poss,
                         "ball_x": np.linspace(-40, 40, n), "ball_y": 0.0,
                         "is_detected_ball": True})


def test_orient_home_attacks_right_in_both_halves():
    df = pd.DataFrame({"period": [1, 2], "x": [10.0, 10.0], "y": [5.0, 5.0],
                       "ball_x": [1.0, 1.0], "ball_y": [2.0, 2.0]})
    out = orient_to_team(df, ["left_to_right", "right_to_left"], focus_is_home=True)
    assert out.x.tolist() == [10.0, -10.0]
    assert out.ball_x.tolist() == [1.0, -1.0]      # ball flips together with the players
    out_away = orient_to_team(df, ["left_to_right", "right_to_left"], focus_is_home=False)
    assert out_away.x.tolist() == [-10.0, 10.0]


def test_single_spell_duration_and_box_entry():
    f, spells = pl.build_spells(toy(range(1, 101)))
    assert len(spells) == 1
    assert spells.duration_s.iloc[0] == pytest.approx(10.0)
    assert bool(spells.reached_box.iloc[0])


def test_frame_gap_splits_a_spell():
    frames = list(range(1, 51)) + list(range(200, 251))     # video gap in the middle
    f, spells = pl.build_spells(toy(frames))
    assert len(spells) == 2


def test_frame_metrics_on_toy_shape():
    xs = np.linspace(-40, -10, 10)
    ys = np.array([-20.0, 20.0] * 5)
    g = pd.DataFrame({"xd": xs, "yd": ys, "bxd": -25.0, "byd": 0.0, "is_detected": True})
    m = pl._frame_metrics(g)
    assert m["block_height"] == pytest.approx(27.5)
    assert m["depth"] == pytest.approx(30.0)
    assert m["width"] == pytest.approx(40.0)
    assert m["behind_ball"] == 5
    assert m["hull_area"] > 0

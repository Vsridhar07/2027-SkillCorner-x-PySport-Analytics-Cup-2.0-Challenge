import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mplsoccer import Pitch

from . import pipeline as pl
from .analysis import METRICS, median_table

COLORS = {"fast counter": "#257de0", "wing-driven": "#f47230", "slow build-up": "#00b894"}
OFFSET = {"fast counter": 0.22, "wing-driven": 0.0, "slow build-up": -0.22}


def evidence_figure(res, path=None):
    labels = list(METRICS.values())
    ypos = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    for t in pl.TARGET:
        r = res[res.attack_type == t].set_index("metric").loc[labels]
        y = ypos + OFFSET[t]
        ax.hlines(y, r.lo, r.hi, color=COLORS[t], lw=2)
        ax.plot(r.d, y, "o", color=COLORS[t], ms=8, mec="white", mew=1.5, label=t, zorder=3)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, color="#191919")
    ax.set_xlabel("Standardised difference: attack stopped minus attack reached the box\n"
                  "(positive = larger when the defence held; bars = 95% CI, resampling matches)",
                  color="#666666")
    ax.set_title("Defensive shape in the second before the attack enters the final third",
                 loc="left", color="#191919")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def blueprint_figure(df, path=None):
    tab = median_table(df)
    pitch = Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68,
                  pitch_color="white", line_color="#999999")
    fig, axs = pitch.draw(nrows=1, ncols=3, figsize=(15, 6.5))
    col = {"stopped": "#6a4ce2", "reached box": "#ec4647"}
    for ax, t in zip(axs, ["fast counter", "wing-driven", "slow build-up"]):
        ax.set_xlim(-54, 1)
        ax.plot([-17.5, -17.5], [-34, 34], color="#666666", lw=1, ls=":")
        ax.text(-17.5, 35.5, "ball enters\nfinal third", ha="center", va="bottom",
                fontsize=8, color="#666666", clip_on=False)
        ax.text(-52.5, 35.5, "own goal", ha="left", va="bottom", fontsize=8,
                color="#666666", clip_on=False)
        for oc_, c in col.items():
            r = tab.loc[(t, oc_)]
            off = 0.35 if oc_ == "stopped" else -0.35     # cosmetic nudge so overlapping lines stay visible
            x = r.line_height_entry - 52.5 + off
            ax.plot([x, x], [-34, 34], color=c, lw=3, ls="-" if oc_ == "stopped" else "--")
        s, rb = tab.loc[(t, "stopped")], tab.loc[(t, "reached box")]
        ax.set_title(t, color="#191919", pad=26)
        ax.set_xlabel(f"line height: {s.line_height_entry} m (stopped) vs {rb.line_height_entry} m (box)\n"
                      f"nearest defender to ball: {s.nearest_def_entry} m vs {rb.nearest_def_entry} m",
                      color="#666666", fontsize=9)
    handles = [Line2D([0], [0], color=col["stopped"], lw=3, label="attack stopped"),
               Line2D([0], [0], color=col["reached box"], lw=3, ls="--", label="attack reached the box")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Median defensive line in the second before the attack enters the final third",
                 color="#191919")
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig

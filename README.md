# Attack-adaptive defensive structure profiler

Entry to the SkillCorner x PySport Analytics Cup 2.0, Football track (Defensive Positioning).
Video (3 min): to be added

## Question

Coaches set up a defensive structure differently against a patient possession side, a counter-attacking side and a side that works through its wingers. Does the shape a defence has when an attack reaches the final third differ between attacks that are stopped and attacks that reach the penalty area, and does that depend on how the attack was built?

## What this does

The tool splits each match into possession spells, labels the attacking style of each spell, and measures the defending team's shape at the moment the attack reaches the final third. Attack style is defined by how the attack is built, never by how it ends, so outcomes can be compared fairly:

- **Fast counter:** starts within 3 s of a turnover in the attacker's own half, moves at least 3 m/s towards goal in its first 5 s, lasts at most 20 s.
- **Wing-driven:** at least half of the spell is played with the ball in the wide channels.
- **Slow build-up:** lasts at least 15 s.

For attacks that reached the final third, I take the second before the ball first entered it and compute, for the defending outfield players: line height (mean distance from own goal of the four deepest players), block height, depth, width, convex-hull area, how many players are goal-side of the ball, and the distance of the nearest defender to the ball. The outcome is whether the attack reached the penalty area.

Data: the 20 A-League 2024/25 matches of SkillCorner broadcast tracking data listed in the competition's open-data repository. No other data is used. The data is downloaded at run time and is not part of this repository.

## Findings

Of 1,810 attacks that reached the final third (232 counters, 946 wing-driven, 632 slow build-ups), 37%, 29% and 53% went on to reach the penalty area.

![Figure 1](results/evidence.png)
*Figure 1. Standardised difference in defensive shape between stopped attacks and attacks that reached the box. Bars are 95% intervals from resampling whole matches.*

![Figure 2](results/blueprint.png)
*Figure 2. Median defensive line when the ball enters the final third, stopped vs reached the box.*

- **Defenders were closer to the ball when attacks were stopped,** in all three attack types: a median of 4.4 m when stopped against 4.9 m (counters), 5.5 m (wing-driven) and 5.4 m (slow build-up) when the attack reached the box.
- **Against wing-driven and slow build-up attacks, a higher defensive line went with fewer box entries:** the median line stood 24.9 m from goal when stopped against 20.8 m otherwise for wing play, and 30.0 m against 27.6 m for build-up. Against counters the line height did not differ (35.8 m vs 36.8 m); stopped counters faced a shape about 3 m wider.
- **These two measures hold up in a regression** that also adjusts for the ball's lateral position, the half and the other shape measures, with standard errors clustered by match. Per standard deviation, a nearest defender 4.4 m further away goes with 1.5 times the odds of reaching the box (95% CI 1.36 to 1.65), and a line about 11 m higher goes with 0.61 times the odds (0.52 to 0.72). The counter estimate for line height is very imprecise (86 box entries) and I treat it as tentative.
- **Rest defence and width point the same way, less firmly.** More outfield players goal-side of the ball went with lower odds of a box entry (0.82 pooled, 0.83 for wing-driven; the intervals for the other two types are wide), and a wider shape also went with lower odds, clearly so against counters (0.56, 95% CI 0.38 to 0.82). Depth showed no consistent pattern.

The differences are modest, a few metres on line height and about a metre on the nearest defender, so this is evidence about tendencies, not rules.

## Limitations

- These are associations in observational data, not causal effects. A defence that has already dropped deep may simply be losing the attack.
- One league season and 20 matches. With 20 clusters, match-clustered intervals may be slightly optimistic.
- About 30% of defenders' positions in the analysed windows are extrapolated rather than seen on camera. Repeating the analysis on the 1,426 attacks with at least 60% observed defenders gave the same pattern.
- The attack-type thresholds are my own choices. I do not control for team quality or scoreline.

## Reproduce

Python 3.10 or newer.

```bash
git clone https://github.com/Vsridhar07/2027-SkillCorner-x-PySport-Analytics-Cup-2.0-Challenge.git
cd 2027-SkillCorner-x-PySport-Analytics-Cup-2.0-Challenge
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q            # 4 tests

# Quick check on one match (a few minutes)
PYTHONPATH=src python -m dsp.run --matches 1886347 --boot 200 --out-dir /tmp/check

# Full run: all 20 matches, writes tables and figures to results/
# (first run downloads the data, roughly 15 to 30 minutes)
PYTHONPATH=src python -m dsp.run
```

Windows PowerShell: set `$env:PYTHONPATH="src"` before `python -m dsp.run`. The code is in `src/dsp/` (`pipeline.py` spells and metrics, `analysis.py` statistics, `figures.py` plots, `run.py` command line). `notebooks/01_load_and_plot.ipynb` is my exploration notebook, kept for reference.

## Open-source potential and next steps

The package is MIT-licensed and works on any SkillCorner tracking match. Natural extensions are per-team profiles against the benchmarks, marking assignment, and using the body-pose data to check where defenders are facing.

Data: SkillCorner open data. Licence: MIT (`LICENSE.md`).

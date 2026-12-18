"""python -m dsp.run [--data-dir data] [--out-dir results] [--matches ID ...] [--boot 2000]"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")

from . import pipeline as pl
from . import analysis as an
from . import figures as fg


def main():
    p = argparse.ArgumentParser(description="Attack-adaptive defensive structure profiler")
    p.add_argument("--data-dir", default="data", help="cache folder for downloaded match files")
    p.add_argument("--out-dir", default="results", help="where tables and figures are written")
    p.add_argument("--matches", nargs="*", type=int, default=None, help="subset of match ids (default: all)")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    a = p.parse_args()

    ids = a.matches or pl.list_match_ids()
    table = an.build_table(ids, a.data_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    table.to_csv(os.path.join(a.out_dir, "spells.csv"), index=False)

    ana = an.final_third_attacks(table)
    print(ana.groupby("attack_type").agg(n=("spell", "size"), box_rate=("reached_box", "mean")).round(2))

    res = an.effect_sizes(ana, B=a.boot)
    res.to_csv(os.path.join(a.out_dir, "effect_sizes.csv"), index=False)
    fg.evidence_figure(res, os.path.join(a.out_dir, "evidence.png"))
    fg.blueprint_figure(ana, os.path.join(a.out_dir, "blueprint.png"))
    an.median_table(ana).to_csv(os.path.join(a.out_dir, "median_shape.csv"))
    try:
        reg = an.regression(ana)
        reg.round(3).to_csv(os.path.join(a.out_dir, "regression.csv"), index=False)
        print(reg.round(2).to_string(index=False))
    except Exception as e:                       # e.g. too few matches in a quick test run
        print("regression skipped:", e)
    print("done. outputs in", a.out_dir)


if __name__ == "__main__":
    main()

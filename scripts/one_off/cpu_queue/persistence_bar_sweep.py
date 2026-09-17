#!/usr/bin/env python
"""Persistence-admission bar sweep (review 2026-09-17, parked → queued 13:05). The adopted 41-lineage map admits a
region when it is valid at its rung AND reproduced at the neighbouring rungs at Jaccard ≥ 0.5 (s49, JBAR). The bar was
never swept. This re-runs the UNCHANGED s49 `persist` on the existing ladders with JBAR ∈ {0.3, 0.4, 0.5, 0.6, 0.7} into
separate roots (`content_regions/persistence_sweep/bar{b}/`) and tabulates lineage count, cell coverage and median
lineage size per frame and bar; the registered bar (0.5) is one row of the curve. Nothing in the adopted outputs is
touched. CPU minutes.
"""
import os, sys, json, time
import numpy as np, pandas as pd
G = "/home/jubooz/landscape_signatures/graph_pipeline"; sys.path.insert(0, G)
import s44_content_regions as S44   # noqa: E402
import s49_persistence_stl as S49   # noqa: E402
import types

BARS = [0.3, 0.4, 0.5, 0.6, 0.7]
ROOT0 = S44.out_root()
SWEEP = os.path.join(ROOT0, "persistence_sweep")


def main():
    os.makedirs(SWEEP, exist_ok=True)
    rows = []
    for b in BARS:
        out_root = os.path.join(SWEEP, f"bar{b}")
        os.makedirs(os.path.join(out_root, "persistence"), exist_ok=True); os.makedirs(os.path.join(out_root, "maps"), exist_ok=True)   # s49 also writes a map per frame
        S49.JBAR = b
        S44.out_root = lambda r=out_root: r                     # persistence outputs go under the sweep root
        # s49 reads the frames' cells/regions through S44.frame_dir(fr) -> out_root()/<fr>; link the adopted frame dirs
        for fr in ("F3", "FD", "RAW"):
            src = os.path.join(ROOT0, fr); dst = os.path.join(out_root, fr)
            if os.path.isdir(src) and not os.path.exists(dst):
                os.symlink(src, dst)
        S49.cmd_persist(types.SimpleNamespace(frames="F3,FD,RAW", seed=0))
        for fr in ("F3", "FD", "RAW"):
            cp = os.path.join(out_root, "persistence", fr, "cells_persistent.parquet")
            if not os.path.exists(cp):
                continue
            c = pd.read_parquet(cp); sizes = c.groupby("lineage").size()
            n_cells_total = len(pd.read_parquet(os.path.join(ROOT0, fr, "cells.parquet")))
            rows.append({"bar": b, "frame": fr, "lineages": int(c.lineage.nunique()), "coverage": float(len(c) / n_cells_total),
                         "median_cells": float(sizes.median()), "min_cells": int(sizes.min())})
            print(f"bar {b} {fr}: {c.lineage.nunique()} lineages, coverage {len(c) / n_cells_total:.3f}, median {sizes.median():.0f} cells", flush=True)
    df = pd.DataFrame(rows); df.to_parquet(os.path.join(SWEEP, "sweep.parquet"), index=False)
    lines = [f"# Persistence-admission bar sweep ({time.strftime('%F %H:%M')}; registered bar 0.5; s49 unchanged)", "",
             "| bar | frame | lineages | cell coverage | median cells | min cells |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.bar} | {r.frame} | {r.lineages} | {r.coverage:.1%} | {r.median_cells:.0f} | {r.min_cells} |" for r in df.itertuples()]
    open(os.path.join(SWEEP, "sweep.md"), "w").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

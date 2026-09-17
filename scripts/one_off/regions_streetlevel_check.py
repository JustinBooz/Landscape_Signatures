#!/usr/bin/env python
"""Robustness of the adopted content regions to the user-generated sources (user 2026-09-17: the lineage montages
show close-ups of plants / animals / fungi and interiors from Flickr and Commons; "run all three measurements").

Re-runs the registered s44 fields + regions on the FD frame with the Flickr and Commons frames EXCLUDED from the
per-cell draw (everything else identical: cap 120 per cell, capture residualisation, halves, K ladder, GRF null with
a reduced draw count — only the PARTITION is compared, not the per-region tests), writing to a separate root
`content_regions_streetlevel/`, then compares with the adopted map:
  - per adopted lineage (41, `persistence/FD/cells_persistent.parquet`): best Jaccard against ANY rung of the
    street-level ladder (the s44 reproducibility statistic), and whether it clears the registered bar 0.5;
  - ARI between the all-source and street-level partitions at every rung of the ladder (common cells);
  - the share of drawn frames removed per cell (how much of the field the UGC sources carried).
s44 is imported and its draw / output root are replaced at runtime (module file untouched: its battery marker pins the
file's sha and another session's chain runs on it). CPU only.
"""
import json
import os
import sys
import time
import types

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
import s44_content_regions as S44  # noqa: E402
from interrogation import io as iio  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

EXCLUDE = ("flickr", "commons")
ROOT = os.path.join(iio.out_dir(S44.ANCHOR), "content_regions_streetlevel")
N_NULL = int(os.environ.get("N_NULL", "50"))


def log(m):
    print(f"[streetlevel {time.strftime('%H:%M:%S')}] {m}", flush=True)


_draw_orig = S44._draw_rows


def _draw_streetlevel(seed=20260911):
    fu = _draw_orig(seed)
    src = iio.manifest_cols(["source"], S44.ANCHOR).source.to_numpy()[fu.row.to_numpy()]
    keep = ~np.isin(src, EXCLUDE)
    removed = pd.Series(~keep).groupby(fu.cell.to_numpy()).mean()
    out = fu[keep].reset_index(drop=True)
    os.makedirs(ROOT, exist_ok=True)
    removed.rename("ugc_share_of_draw").to_frame().to_parquet(os.path.join(ROOT, "ugc_share_per_cell.parquet"))
    log(f"draw: {len(fu):,} rows -> {len(out):,} after excluding {EXCLUDE} ({(~keep).mean():.2%} removed; "
        f"cells with > 50 % removed: {int((removed > 0.5).sum()):,} of {len(removed):,})")
    return out


S44._draw_rows = _draw_streetlevel
S44.out_root = lambda: (os.makedirs(ROOT, exist_ok=True) or ROOT)


def main():
    t0 = time.time()
    a = types.SimpleNamespace(frame="FD", force=False, n_null=N_NULL, seed=0)
    S44.cmd_fields(a)
    log(f"fields done ({(time.time() - t0) / 60:.1f} min)")
    S44.cmd_regions(a)
    log(f"regions done ({(time.time() - t0) / 60:.1f} min)")
    # --- comparison with the adopted map
    adopted = pd.read_parquet(os.path.join(iio.out_dir(S44.ANCHOR), "content_regions", "persistence", "FD", "cells_persistent.parquet"))
    full = pd.read_parquet(os.path.join(iio.out_dir(S44.ANCHOR), "content_regions", "FD", "cells.parquet"))
    street = pd.read_parquet(os.path.join(ROOT, "FD", "cells.parquet"))
    ks = [k for k in S44.KS if f"region_k{k}" in street.columns]
    common = full.merge(street, on="cell", suffixes=("_all", "_st"))
    ari = {k: float(adjusted_rand_score(common[f"region_k{k}_all"], common[f"region_k{k}_st"])) for k in ks}
    # per adopted lineage: best Jaccard at any rung of the street-level ladder
    st = street.set_index("cell")
    lab_ref = adopted.set_index("cell").lineage.reindex(st.index).fillna(-1).astype(int).to_numpy()
    m = lab_ref >= 0                                   # cells inside an adopted lineage (the reference has no -1 class)
    tree = {k: st[f"region_k{k}"].to_numpy()[m] for k in ks}
    best = S44.best_jaccard_any_rung(lab_ref[m], tree)
    lin = pd.DataFrame({"lineage": np.arange(len(best)), "best_jaccard_streetlevel": best})
    lin["reproduced"] = lin.best_jaccard_streetlevel >= S44.JACCARD_BAR
    sizes = adopted.groupby("lineage").size(); lin["n_cells"] = lin.lineage.map(sizes).fillna(0).astype(int)
    lin = lin[lin.n_cells > 0]
    ugc = pd.read_parquet(os.path.join(ROOT, "ugc_share_per_cell.parquet")).ugc_share_of_draw
    lin["ugc_share_of_draw"] = [float(ugc.reindex(adopted.cell[adopted.lineage == L]).mean()) for L in lin.lineage]
    lin.to_parquet(os.path.join(ROOT, "lineage_reproduction.parquet"), index=False)
    rep = {"excluded_sources": list(EXCLUDE), "n_null": N_NULL, "ari_by_K": ari, "n_common_cells": int(len(common)),
           "lineages": int(len(lin)), "lineages_reproduced_at_bar": int(lin.reproduced.sum()),
           "best_jaccard_median": float(lin.best_jaccard_streetlevel.median()), "best_jaccard_min": float(lin.best_jaccard_streetlevel.min()),
           "ugc_share_of_draw_overall": float(ugc.mean()), "when": time.strftime("%F %H:%M"), "minutes": (time.time() - t0) / 60}
    json.dump(rep, open(os.path.join(ROOT, "streetlevel_check.json"), "w"), indent=2)
    lines = [f"# Content regions without the user-generated sources ({', '.join(EXCLUDE)} excluded from the draw) — {rep['when']}", "",
             f"Adopted map: 41 persistent FD lineages (all sources). Street-level map: the same instrument with {', '.join(EXCLUDE)} removed "
             f"({rep['ugc_share_of_draw_overall']:.1%} of the drawn frames), GRF null {N_NULL} draws (partition compared, tests not re-read).", "",
             f"- **lineages reproduced by some rung of the street-level ladder (Jaccard ≥ {S44.JACCARD_BAR}): {rep['lineages_reproduced_at_bar']} of {rep['lineages']}**; "
             f"best Jaccard median {rep['best_jaccard_median']:.2f}, min {rep['best_jaccard_min']:.2f}",
             "- ARI all-source vs street-level at matched rungs: " + " · ".join(f"K{k} {v:.2f}" for k, v in ari.items()), "",
             "| lineage | cells | UGC share of its draw | best Jaccard (street-level, any rung) | reproduced |", "|---|---|---|---|---|"]
    lines += [f"| {int(r.lineage)} | {int(r.n_cells):,} | {r.ugc_share_of_draw:.1%} | {r.best_jaccard_streetlevel:.2f} | {'yes' if r.reproduced else 'no'} |"
              for r in lin.sort_values("best_jaccard_streetlevel").itertuples()]
    open(os.path.join(ROOT, "streetlevel_check.md"), "w").write("\n".join(lines) + "\n")
    log(f"DONE: {rep['lineages_reproduced_at_bar']}/{rep['lineages']} lineages reproduced; ARI {ari}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

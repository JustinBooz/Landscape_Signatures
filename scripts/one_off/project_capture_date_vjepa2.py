#!/usr/bin/env python
"""
Add `capture_date` to the vjepa2 manifest by projecting it from vith16plus
through the F8 alignment map (outputs/cross_variant_alignment.parquet,
hub = vith16plus, row i = vith manifest row i). CONFIDENT rows only —
non-confident vjepa2 rows get NaT (s24 maps those to season="missing").

Why: project_sidecars_vjepa2.py projected NUISANCE_PROJECT =
[source, image_type, is_ugc, suffix, pano_id] but not capture_date, so the
s24 PERMANOVA season factor was degenerate on vjepa2 (and crashed pre-fix).

Atomic write (tmp + rename); row order and all existing columns unchanged.
Idempotent: skips if capture_date already present (--force to redo).
"""
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
ALIGN = os.path.join(GP, "outputs", "cross_variant_alignment.parquet")
VH_MAN = os.path.join(GP, "outputs_vith16plus", "manifest.parquet")
VJ_MAN = os.path.join(GP, "outputs_vjepa2", "manifest.parquet")


def main(force=False):
    import pyarrow.parquet as pq
    if "capture_date" in pq.read_schema(VJ_MAN).names and not force:
        print("[capture_date] already present on vjepa2 manifest — skipping")
        return 0
    for p in (ALIGN, VH_MAN, VJ_MAN):
        assert os.path.exists(p), f"missing input: {p}"
    marker = os.path.join(GP, "outputs_vjepa2", "META_ALIGNMENT_REPAIRED.marker")
    assert os.path.exists(marker), "vjepa2 META_ALIGNMENT_REPAIRED.marker absent"

    al = pd.read_parquet(ALIGN, columns=["image_id_vjepa2", "confident"])
    vh_date = pd.read_parquet(VH_MAN, columns=["capture_date"])["capture_date"]
    assert len(al) == len(vh_date), (
        f"alignment rows {len(al):,} != vith manifest rows {len(vh_date):,} "
        "(hub contract broken)")

    conf = al["confident"].to_numpy().astype(bool)
    lut = pd.Series(vh_date.to_numpy()[conf],
                    index=al["image_id_vjepa2"].to_numpy()[conf])
    dup = lut.index.duplicated()
    if dup.any():
        print(f"[capture_date] WARNING: {dup.sum():,} duplicate vjepa2 ids "
              "among confident rows — keeping first")
        lut = lut[~dup]

    vj = pd.read_parquet(VJ_MAN)
    vj["capture_date"] = vj["image_id"].map(lut)
    n_ok = vj["capture_date"].notna().sum()
    print(f"[capture_date] projected {n_ok:,}/{len(vj):,} rows "
          f"({100.0 * n_ok / len(vj):.2f}%) via confident alignment")
    assert n_ok > 0.95 * len(vj), "projection coverage <95% — refusing to write"

    # sanity: parseable months on the projected values
    mon = pd.to_datetime(vj["capture_date"], errors="coerce").dt.month
    print(f"[capture_date] parseable months: {mon.notna().sum():,} "
          f"({sorted(mon.dropna().unique().astype(int).tolist())})")

    tmp = VJ_MAN + ".tmp"
    vj.to_parquet(tmp, index=False)
    os.rename(tmp, VJ_MAN)
    print(f"[capture_date] wrote {VJ_MAN} ({len(vj):,} rows, {vj.shape[1]} cols)")
    return 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))

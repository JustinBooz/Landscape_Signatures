#!/usr/bin/env python
"""Dump the members of AIM's non-giant components at the real-merge-gap cut
(the ~1.2k-frame population behind the gap_ratio=6.94 archipelago signal)."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R = "/home/jubooz/landscape_signatures"
mst = np.load(f"{R}/graph_pipeline/outputs_v2_aim/hdbscan_mst_native4096_k50_ms0.npy")
w = mst[:, 2].astype(np.float64)
ws = np.sort(w)
p999 = np.quantile(ws, 0.999)
real = ws[ws <= 5 * p999]
gi = int(np.argmax(np.diff(real)))
thr = float(real[gi])
keep = w <= thr
n = mst.shape[0] + 1
g = coo_matrix((np.ones(int(keep.sum()), np.int8),
                (mst[keep, 0].astype(np.int64), mst[keep, 1].astype(np.int64))),
               shape=(n, n))
ncc, lbl = connected_components(g, directed=False)
sizes = np.bincount(lbl)
giant = int(np.argmax(sizes))
out = np.flatnonzero(lbl != giant)
m = pd.read_parquet(f"{R}/graph_pipeline/outputs_v2_aim/manifest.parquet",
                    columns=["image_uid", "source", "image_type", "sample_key",
                             "embedding_file", "crop_version"])
d = m.iloc[out].copy()
d["component"] = lbl[out]
d["gid_aim"] = out
d.to_parquet(f"{R}/v2_data/logs/aim_outlier_members.parquet", index=False)
print("outliers:", len(out), "| components:", ncc, "| cut:", round(thr, 4))
print("by source:")
print(d["source"].value_counts().to_string())

# QC badge sidecar (QC contract: badge, never delete; consumers decide exclusion).
# Keyed by image_uid; per-variant row positions resolved by manifest join.
import os
os.makedirs(f"{R}/graph_pipeline/outputs_v2_7b/qc", exist_ok=True)
badge = d[["image_uid", "source", "image_type", "component"]].copy()
badge["qc_flag"] = "aim_outlier"
badge["reason"] = ("AIM k=50 single-linkage real-merge-gap tail (cut " + str(round(thr, 4))
                   + "); montage-verified 2026-08-07: extreme-fisheye dashcam hood / "
                     "indoor garage / corrupt frames — capture artifacts, not landscape")
for var, col in (("7b", "gid_7b"), ("aim", "gid_aim2"), ("vjepa2", "gid_vjepa2")):
    mv = pd.read_parquet(f"{R}/graph_pipeline/outputs_v2_{var}/manifest.parquet",
                         columns=["image_uid"])
    pos = pd.Series(np.arange(len(mv)), index=mv["image_uid"])
    badge[col] = badge["image_uid"].map(pos).astype("Int64")
badge = badge.rename(columns={"gid_aim2": "gid_aim"})
p = f"{R}/graph_pipeline/outputs_v2_7b/qc/aim_outlier_flag.parquet"
badge.to_parquet(p, index=False)
print(f"badge sidecar: {len(badge)} rows -> {p}")
print("unresolved per variant:",
      {c: int(badge[c].isna().sum()) for c in ("gid_7b", "gid_aim", "gid_vjepa2")})

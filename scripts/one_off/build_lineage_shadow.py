#!/usr/bin/env python
"""Shadow repository root for running the CERTIFIED zone-based instruments (s34 local axes, s38 extent) on the FD persistent
LINEAGES without editing their code or touching their zone outputs (backfill ruling 2026-09-12).

The instruments locate everything through `interrogation.io.out_dir()`, which resolves to `$LS_REPO/graph_pipeline/outputs_v2_*`
when LANDSCAPE_VARIANT is unset. The shadow root mirrors the repository with symlinks, except:
  graph_pipeline/outputs_v2_7b/variety_field/native4096/dimzones_assignment.parquet + zones_fullk.parquet
      -> the 10,427 variety sites labelled by the FD lineage of their nearest F3 cell (<= 1.5 km; unlabelled sites dropped),
         zone_z_joint_k{2..48} all = lineage (persistence 1 by construction; the s34 ranking badge is then uninformative — noted)
  graph_pipeline/outputs_v2_7b/local_axes, local_axes_FD      -> fresh (outputs land here)
  graph_pipeline/outputs_v2_7b/env_axes/{F3,FD}                -> real dirs of per-file symlinks (extent outputs land here)
Run: env -u LANDSCAPE_VARIANT LS_REPO=<shadow> python <shadow>/graph_pipeline/s34_local_axes.py derive --frame FD
"""
import os, sys
import numpy as np, pandas as pd

REPO = "/home/jubooz/landscape_signatures"
SHADOW = os.path.join(REPO, "v2_data", "shadow_lineages")
GP = os.path.join(REPO, "graph_pipeline"); O7 = os.path.join(GP, "outputs_v2_7b")


def link_all(src, dst, skip=()):
    os.makedirs(dst, exist_ok=True)
    for e in os.listdir(src):
        if e in skip:
            continue
        d = os.path.join(dst, e)
        if not os.path.lexists(d):
            os.symlink(os.path.join(src, e), d)


def main():
    os.makedirs(SHADOW, exist_ok=True)
    for e in ("v2_data", "config", "scripts", ".env"):
        d = os.path.join(SHADOW, e); s = os.path.join(REPO, e)
        if os.path.exists(s) and not os.path.lexists(d):
            os.symlink(s, d)
    link_all(GP, os.path.join(SHADOW, "graph_pipeline"), skip=("outputs_v2_7b",))
    so7 = os.path.join(SHADOW, "graph_pipeline", "outputs_v2_7b")
    link_all(O7, so7, skip=("variety_field", "local_axes", "local_axes_FD", "env_axes"))
    for e in ("local_axes", "local_axes_FD"):
        os.makedirs(os.path.join(so7, e), exist_ok=True)
    link_all(os.path.join(O7, "env_axes"), os.path.join(so7, "env_axes"), skip=("F3", "FD"))
    for fr in ("F3", "FD"):
        link_all(os.path.join(O7, "env_axes", fr), os.path.join(so7, "env_axes", fr), skip=("extent_profile.parquet", "extent_summary.parquet", "extent_meta.json", "variogram.npz"))
    vf = os.path.join(O7, "variety_field", "native4096"); svf = os.path.join(so7, "variety_field", "native4096")
    link_all(vf, svf, skip=("dimzones_assignment.parquet", "zones_fullk.parquet"))
    # lineage-labelled sites
    Z = pd.read_parquet(os.path.join(vf, "dimzones_assignment.parquet"))
    cp = pd.read_parquet(os.path.join(O7, "content_regions", "persistence", "FD", "cells_persistent.parquet"))
    from scipy.spatial import cKDTree
    cxy = np.stack([(cp.gx.to_numpy() + 0.5) * 1000.0, (cp.gy.to_numpy() + 0.5) * 1000.0], 1)
    d, i = cKDTree(cxy).query(Z[["e", "n"]].to_numpy(np.float64))
    lin = cp.lineage.to_numpy()[i]; lin = np.where(d <= 1500.0, lin, -1)
    keep = lin >= 0
    Zl = Z[keep].copy()
    for c in [c for c in Zl.columns if c.startswith("zone_z_")]:
        Zl[c] = lin[keep]
    Zl["zone_z_joint_k48"] = lin[keep]
    Zl.to_parquet(os.path.join(svf, "dimzones_assignment.parquet"), index=False)
    F = pd.DataFrame({"site_id": Zl.site_id.to_numpy()})
    for K in range(2, 49):
        F[f"zone_z_joint_k{K}"] = lin[keep]
    F.to_parquet(os.path.join(svf, "zones_fullk.parquet"), index=False)
    print(f"shadow {SHADOW}: {int(keep.sum()):,}/{len(Z):,} sites labelled by {len(np.unique(lin[keep]))} lineages")


if __name__ == "__main__":
    main()

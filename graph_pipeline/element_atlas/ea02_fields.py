#!/usr/bin/env python
"""ea02 — 1-km cell fields of every element on the anchor corpus: mean raw code,
incidence, and the CAPTURE-RESIDUALIZED mean (within-cell fixed-effects OLS on
the registered capture factors, closed form; the Plate-I residualization idiom
ported to elements). Outputs <atlas>/fields/{field_mean_raw,field_incidence,
field_mean_resid}.npy (n_cells × n_elements float32 memmaps), cells.parquet,
fields_meta.json. Heavy (CSR codes ~15 GB): real-data runs go through the
gated queue only. Skips if fields_meta.json exists."""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse

from ea_common import (REPO, atlas_dir, capture_design, cell_coords, cell_fields,
                       cell_key, load_registration, log)

STEP = "ea02"


def capture_factors(variant, rows, reg):
    """Registered capture factors for the selected rows, from the manifest."""
    from interrogation import io as iio
    cols = list(reg["capture_factors"]["factors"])
    need = [c for c in cols if c != "capture_month"] + (
        ["capture_date"] if "capture_month" in cols else [])
    m = iio.manifest_cols(need, variant)
    m = m.iloc[rows]
    fac = {}
    for c in cols:
        if c == "capture_month":
            d = pd.to_datetime(m.capture_date, errors="coerce")
            v = d.dt.month.fillna(0).astype(int).astype(str).to_numpy()
        elif c == "is_ugc":
            v = m[c].fillna(False).astype(bool).astype(str).to_numpy()
        else:
            v = m[c].fillna("<na>").astype(str).to_numpy()
        fac[c] = v
    return fac


def run(variant, reg, force=False):
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    d = reg["dictionary"]
    stem = f"sae_{d['tag']}_m{d['dict_size']}_k{d['k']}"
    idir = os.path.join(iio.out_dir(variant), "interrogation")
    adir = atlas_dir(variant); fdir = os.path.join(adir, "fields")
    os.makedirs(fdir, exist_ok=True)
    meta_p = os.path.join(fdir, "fields_meta.json")
    if os.path.exists(meta_p) and not force:
        log(STEP, f"SKIP (exists) {meta_p}"); return 0
    t0 = time.time()
    mask, prov = FP.train_selector(variant)
    rows = np.flatnonzero(mask)
    log(STEP, f"selector rows {len(rows):,} ({prov})")
    fu_p = os.path.join(adir, "units", "frame_units.parquet")
    if not os.path.exists(fu_p):
        raise SystemExit("[ea02] units/frame_units.parquet missing — run ea03 first")
    fu = pd.read_parquet(fu_p, columns=["row", "cluster"])
    if not np.array_equal(fu.row.to_numpy(), rows):
        raise SystemExit("[ea02] selector rows differ from ea03 frame_units — rerun ea03")
    xy = iio.lv95(variant)[rows]
    cell_m = float(reg["lattice"]["cell_m"])
    gx, gy = cell_coords(xy, cell_m)
    cid = cell_key(gx, gy)
    fac = capture_factors(variant, rows, reg)
    X, names = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"]))
    log(STEP, f"design {X.shape[1]} columns: {names}")
    codes = sparse.load_npz(os.path.join(idir, f"{stem}_codes.npz")).tocsr()
    if codes.shape[0] != mask.shape[0]:
        raise SystemExit(f"codes rows {codes.shape[0]} != manifest {mask.shape[0]}")
    codes = codes[rows]
    log(STEP, f"codes {codes.shape} nnz {codes.nnz:,} loaded {time.time()-t0:.0f}s")
    # descriptive composition: element mass per effective cluster (frame level)
    cl = fu.cluster.to_numpy(); ok = cl >= 0; K = int(cl.max()) + 1 if ok.any() else 0
    if K:
        Oc = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32),
                                (cl[ok], np.flatnonzero(ok))), shape=(K, codes.shape[0]))
        comp = np.asarray((Oc @ codes).todense(), dtype=np.float32)      # K x M mass
        pres = np.asarray((Oc @ (codes > 0).astype(np.float32)).todense(), dtype=np.float32)
        np.save(os.path.join(fdir, "composition_mass.npy"), comp)
        np.save(os.path.join(fdir, "composition_count.npy"), pres)
        np.save(os.path.join(fdir, "composition_cluster_n.npy"), np.bincount(cl[ok], minlength=K))
    del fu
    # caption-frame codes for ea05 (the identity-screened caption sample only)
    cap_p = os.path.join(REPO, "v2_data", "caption_campaign", "frames.parquet")
    if os.path.exists(cap_p):
        cap = pd.read_parquet(cap_p, columns=["image_uid"])
        uid = iio.manifest_cols(["image_uid"], variant).image_uid.to_numpy()
        pos = pd.Series(np.arange(len(uid)), index=uid)
        grow = pos.reindex(cap.image_uid.to_numpy()).to_numpy()
        ok = np.isfinite(grow)
        grow = grow[ok].astype(np.int64)
        sel_pos = np.searchsorted(rows, grow); sel_pos = np.clip(sel_pos, 0, len(rows) - 1)
        hit = rows[sel_pos] == grow
        sparse.save_npz(os.path.join(fdir, "caption_codes.npz"), codes[sel_pos[hit]].tocsr())
        np.save(os.path.join(fdir, "caption_uids.npy"), cap.image_uid.to_numpy()[ok][hit].astype(str))
        log(STEP, f"caption frames in selector corpus: {int(hit.sum()):,}/{len(cap):,}")
    res = cell_fields(codes, cid, X, ridge=float(reg["capture_factors"].get("ridge", 1e-3)),
                      out=fdir, step=STEP)
    cells = res["cells"]
    cells_ref = pd.read_parquet(os.path.join(adir, "cells.parquet"), columns=["cell"]).cell.to_numpy()
    if not np.array_equal(cells, cells_ref):
        raise SystemExit("[ea02] cell set differs from ea03 cells.parquet")
    np.save(os.path.join(fdir, "capture_beta.npy"), res["beta"].astype(np.float32))
    np.save(os.path.join(fdir, "r2_within.npy"), res["r2_within"].astype(np.float32))
    meta = {"variant": variant, "n_rows": int(len(rows)), "n_cells": int(len(cells)),
            "n_elements": int(codes.shape[1]), "cell_m": cell_m,
            "design_columns": names, "selector_provenance": str(prov),
            "r2_within_median": float(np.nanmedian(res["r2_within"])),
            "r2_within_q90": float(np.nanquantile(res["r2_within"], 0.9)),
            "files": ["field_mean_raw.npy", "field_incidence.npy", "field_mean_resid.npy"],
            "shape": [int(len(cells)), int(codes.shape[1])], "dtype": "float32",
            "seconds": time.time() - t0}
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1)
    log(STEP, f"{len(cells):,} cells × {codes.shape[1]:,} elements; within-cell capture R² "
              f"median {meta['r2_within_median']:.3f} q90 {meta['r2_within_q90']:.3f} "
              f"({meta['seconds']:.0f}s) -> {fdir}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    reg = load_registration()
    return run(a.variant or reg["anchor_variant"], reg, a.force)


if __name__ == "__main__":
    raise SystemExit(main())

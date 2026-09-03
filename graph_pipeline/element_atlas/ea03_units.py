#!/usr/bin/env python
"""ea03 — (runs BEFORE ea02) the unit tables: for every selected frame, its signature-frame
membership (certified joint zones at the registered cuts, by nearest 2-km
lattice node; the effective final partition K=324 by the single rigor
definition) and its external-layer classes (STL typology + flags, biogeoregion,
canton, BFS municipality); then the per-1-km-cell majority class per layer.
Absent registered layers are REPORTED absent, never imputed.
Outputs <atlas>/units/frame_units.parquet, cell_units.parquet, units_meta.json."""
from __future__ import annotations
import argparse
import json
import os

import numpy as np
import pandas as pd

from ea_common import atlas_dir, load_registration, log, majority_per_cell

STEP = "ea03"


def zone_rungs(variant, reg, xy):
    """Frame -> zone label per registered cut, via nearest lattice node.
    Frames whose nearest node is not a site are -1 (unassigned; excluded)."""
    from interrogation import io as iio
    sf = reg["signature_frame"]
    p = os.path.join(iio.out_dir(variant), sf["zone_source"])
    dz = pd.read_parquet(p)
    e0, n0 = float(dz.e.min()), float(dz.n.min())
    step = float(sf.get("lattice_m", 2000))
    # infer the lattice origin from the sites themselves (gx = round((e-e0)/step))
    gx = np.round((dz.e.to_numpy() - e0) / step).astype(np.int64)
    gy = np.round((dz.n.to_numpy() - n0) / step).astype(np.int64)
    key = (gx << 20) + gy
    fx = np.round((xy[:, 0] - e0) / step).astype(np.int64)
    fy = np.round((xy[:, 1] - n0) / step).astype(np.int64)
    fkey = (fx << 20) + fy
    order = np.argsort(key); ks = key[order]
    pos = np.searchsorted(ks, fkey)
    pos = np.clip(pos, 0, len(ks) - 1)
    hit = ks[pos] == fkey
    site_row = np.where(hit, order[pos], -1)
    out = {}
    for K in sf["zone_rungs"]:
        col = sf["zone_col"].format(K=K)
        lab = dz[col].to_numpy().astype(np.int64)
        z = np.full(len(xy), -1, np.int64)
        z[hit] = lab[site_row[hit]]
        out[f"zone_k{K}"] = z
    return out, {"n_sites": int(len(dz)), "assigned_frac": float(hit.mean()),
                 "source": p, "n_labels": {f"k{K}": int(dz[sf['zone_col'].format(K=K)].nunique())
                                           for K in sf["zone_rungs"]}}


def final_partition(variant, reg, rows):
    from interrogation import io as iio
    import rigor
    fp = reg["signature_frame"]["final_partition"]
    p = os.path.join(iio.out_dir(variant), fp["source"])
    lab = pd.read_parquet(p, columns=[fp["column"]])[fp["column"]].to_numpy()
    keep, ids, inv, n_dropped = rigor.effective_partition(lab, min_size=int(fp["min_size"]))
    full = np.full(len(lab), -1, np.int64); full[keep] = inv
    return full[rows], {"K_effective": int(len(ids)), "n_dropped_rows": int(n_dropped),
                        "source": p, "column": fp["column"], "min_size": int(fp["min_size"])}


def external_layers(variant, reg, rows):
    from interrogation import io as iio
    out = iio.out_dir(variant)
    cols, meta = {}, {}
    L = reg["layers"]
    stl_p = os.path.join(out, "stl_point_validation.parquet")
    if os.path.exists(stl_p):
        stl = pd.read_parquet(stl_p, columns=["TYP_NR", "is_touristic", "is_naturnahe",
                                              "is_seelandschaften"])
        cols["stl_typology"] = stl.TYP_NR.fillna(-1).to_numpy(np.int64)[rows]
        for k, c in (("stl_touristic", "is_touristic"), ("stl_naturnahe", "is_naturnahe"),
                     ("stl_seelandschaft", "is_seelandschaften")):
            v = stl[c].to_numpy()
            cols[k] = np.where(pd.isna(v), -1, v.astype(float)).astype(np.int64)[rows]
        meta["stl"] = "on_disk"
    else:
        meta["stl"] = "ABSENT"
    mk = os.path.join(out, "labes", "muni_key.parquet")
    if os.path.exists(mk):
        m = pd.read_parquet(mk, columns=["bfs_nummer", "biogreg_c6"])
        cols["biogeoregion"] = m.biogreg_c6.fillna(-1).to_numpy(np.int64)[rows]
        cols["bfs_nummer"] = m.bfs_nummer.fillna(-1).to_numpy(np.int64)[rows]
        meta["biogeoregion"] = meta["bfs_nummer"] = "on_disk"
    else:
        meta["biogeoregion"] = meta["bfs_nummer"] = "ABSENT"
    gp = os.path.join(out, "geodata_enriched.parquet")
    if os.path.exists(gp):
        g = pd.read_parquet(gp, columns=["canton"])
        c = g.canton.fillna("<na>").astype(str).to_numpy()[rows]
        codes, uniq = pd.factorize(c)
        codes = codes.astype(np.int64); codes[c == "<na>"] = -1
        cols["canton"] = codes
        meta["canton"] = {"status": "on_disk", "levels": [str(u) for u in uniq]}
    else:
        meta["canton"] = "ABSENT"
    for name in ("language_region", "urban_portrait", "bln", "isos"):
        if name in L:
            meta[name] = f"ABSENT ({L[name]['status']})"
    return cols, meta


def run(variant, reg, force=False):
    from interrogation import io as iio
    adir = atlas_dir(variant); udir = os.path.join(adir, "units")
    os.makedirs(udir, exist_ok=True)
    meta_p = os.path.join(udir, "units_meta.json")
    if os.path.exists(meta_p) and not force:
        log(STEP, f"SKIP (exists) {meta_p}"); return 0
    from interrogation import sae_fitpath as FP
    mask, prov = FP.train_selector(variant)
    rows = np.flatnonzero(mask)
    np.save(os.path.join(udir, "selector_rows.npy"), rows.astype(np.int64))
    xy = iio.lv95(variant)[rows]
    from ea_common import block_key, cell_coords, cell_key
    cell_m = float(reg["lattice"]["cell_m"])
    gx, gy = cell_coords(xy, cell_m)
    fu = pd.DataFrame({"row": rows, "cell": cell_key(gx, gy),
                       "block": block_key(xy, float(reg["lattice"]["block_m"]))})
    zr, zmeta = zone_rungs(variant, reg, xy)
    for k, v in zr.items():
        fu[k] = v
    fu["cluster"], cmeta = final_partition(variant, reg, rows)
    ext, emeta = external_layers(variant, reg, rows)
    for k, v in ext.items():
        fu[k] = v
    fu.to_parquet(os.path.join(udir, "frame_units.parquet"), index=False)
    cs, n_c = np.unique(fu.cell.to_numpy(), return_counts=True)
    cgx, cgy = (cs >> 20), (cs & ((1 << 20) - 1))
    cells = pd.DataFrame({"cell": cs, "gx": cgx.astype(np.int32), "gy": cgy.astype(np.int32),
                          "e": (cgx * cell_m + cell_m / 2).astype(np.float64),
                          "n": (cgy * cell_m + cell_m / 2).astype(np.float64),
                          "n_frames": n_c.astype(np.int32),
                          "powered": n_c >= int(reg["lattice"]["min_frames_per_cell"])})
    cells.to_parquet(os.path.join(adir, "cells.parquet"), index=False)
    cu = pd.DataFrame({"cell": cs})
    class_cols = [c for c in fu.columns if c not in ("row", "cell", "block")]
    for c in class_cols:
        cu[c] = majority_per_cell(fu.cell.to_numpy(), fu[c].to_numpy(), cs)
    cu["block"] = block_key(cells[["e", "n"]].to_numpy(), float(reg["lattice"]["block_m"]))
    cu.to_parquet(os.path.join(udir, "cell_units.parquet"), index=False)
    meta = {"variant": variant, "n_frames": int(len(fu)), "n_cells": int(len(cu)),
            "selector_provenance": str(prov),
            "zones": zmeta, "final_partition": cmeta, "layers": emeta,
            "class_columns": class_cols,
            "n_classes_per_column": {c: int((cu[c] >= 0).sum() and pd.Series(cu[c][cu[c] >= 0]).nunique())
                                     for c in class_cols}}
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1, default=str)
    log(STEP, f"frames {len(fu):,} cells {len(cu):,}; zones assigned "
              f"{zmeta['assigned_frac']:.3f}; K_eff {cmeta['K_effective']}; layers {emeta}")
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

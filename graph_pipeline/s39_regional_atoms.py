#!/usr/bin/env python
"""s39 — regional features on SPARSE atoms (user rulings 2026-09-05 21:45 "Yes, do it",
22:20 "Do the encode pass plus battery you have my permission", 22:30 "go ahead with the
research agents' recommendations").

Instrument: `v2/regional_features_design_note.md` (REGISTERED 2026-09-05 22:30), stage S0
(regional atom test on PLACE CELLS with the community-ecology indicator statistics beside the
registered lift), plus the ordered co-activation motifs (ruling step 3) and channel-A terms
(ruling step 4). Machinery: the Element Atlas core, imported verbatim — `ea_common.cell_fields`
(capture-residualized 1-km cell fields), `ea_common.TorusNull` (self-masked toroidal-shift null,
GPD tail, one BH family), `ea05_language` (Fightin'-Words term contrast on Ø captions). No new
null, no prompts, no names: atoms are numbered, terms are measured caption terms verbatim.

Units (registered answer 1): the 53 joint-K48 zones, cantons, biogeographic regions, altitude
bands, 5-km and 10-km blocks; the 1-km cell level is reported as the field itself (Gini,
Moran's I per atom, top cells). Frames are pseudoreplicates — every statistic is computed on
cells; n_eff (5-km blocks) is reported beside n.

Per atom x class (one BH family, q = 0.01, effect floor |log2 lift| >= 0.5, as ea02/ea04):
  d_obs, z, p (per-pair empirical + GPD), q, log2_lift, incidence_lift        (registered)
  specificity A_g = P(class | atom) group-equalised, fidelity B = P(atom | class) as the mean
  frame incidence (B_frame) and as the cell presence rate (B_cell), IndVal_g = sqrt(A_g * B_cell)
  with a block-bootstrap CI, group-equalised phi, NPMI on cell presence          (ecology, beside)
Per atom x layer: the best site-group UNION (De Caceres 2010 combinations; descriptive).
Per atom: geographic class by the presence rule (zone-specific < 20 % of classes present,
shared 20-80 %, global >= 80 %; "present" = incidence >= half the corpus rate), Gini, Moran's I.
Per class: co-activation motifs among the class's member atoms (pairwise co-firing within the
class's frames vs independence — hypergeometric p, BH within class — and in-class vs out-of-class
NPMI; connected components of the motif graph = candidate motif sets). Characterize, never gate:
every threshold below is a display cut-off recorded in the outputs.

Steps (checkpointed, resumable; each skips when its output exists):
  battery -> units -> fields -> membership -> classify -> motifs -> terms -> report
`membership`, `classify`, `motifs`, `terms` REFUSE on real data without a sha-pinned battery
PASS marker (outputs_synthetic/regional_atoms_battery/REGIONAL_ATOMS_BATTERY_CERTIFIED.marker).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
from element_atlas.ea_common import (TorusNull, bh_q, block_key, capture_design, cell_coords,  # noqa: E402
                                     cell_key, cell_fields, load_registration, log, log2_lift,
                                     majority_per_cell, neff_blocks_per_class)

STEP = "s39"
REPO = os.path.dirname(_HERE)
OUT_NAME = "regional_atoms"
BATTERY_ROOT = os.path.join(_HERE, "outputs_synthetic", "regional_atoms_battery")
MARKER_NAME = "REGIONAL_ATOMS_BATTERY_CERTIFIED.marker"
CODE_FILES = ["s39_regional_atoms.py", os.path.join("element_atlas", "ea_common.py"),
              os.path.join("element_atlas", "ea05_language.py"),
              os.path.join("element_atlas", "ea02_fields.py"),
              os.path.join("element_atlas", "ea03_units.py")]
ALT_EDGES = [400, 600, 800, 1000, 1300, 1600, 2000]          # m a.s.l. -> 8 bands (fixed; TITAN beside)
LAYERS_CLASS = ["zone_k48", "canton", "biogeoregion", "alt_band"]   # class layers (majority per cell)
LAYERS_BLOCK = ["block5", "block10"]                            # lattice keys carried in the unit tables (n_eff, bootstrap)
# Amendment 2026-09-05 22:25 (battery, before real-data use): 5-km/10-km blocks as torus CLASSES inflate the
# family ~40x and push true pairs onto the GPD extrapolation (battery: 1.5 % of inside-blocks recovered);
# the lattice level is therefore reported as Getis-Ord Gi* hot spots of the residual field (5x5-cell window,
# BH q per atom over cells — brief D §2), not as torus classes. The class family stays the registered one.
HOTSPOT_WIN = 5             # cells (5 km) — Gi* neighbourhood
HOTSPOT_Q = 0.01
CLASS_POWER = {"default": {"min_cells": 30, "min_blocks_5km": 15},
               "block5": {"min_cells": 16, "min_blocks_5km": 1},
               "block10": {"min_cells": 50, "min_blocks_5km": 1}}
PRESENT_FRAC = 1.0          # "present" in a class: incidence >= PRESENT_FRAC x corpus incidence (at or above the corpus rate)
RULE_SPECIFIC, RULE_GLOBAL = 0.2, 0.8                            # the s34 presence rule
MOTIF_TOP = 300             # member atoms per class entering the co-firing test (by |z|)
MOTIF_Q, MOTIF_NPMI, MOTIF_DELTA = 0.01, 0.1, 0.1                # display cut-offs (recorded)
N_BOOT = 200


# ----------------------------------------------------------------------------
# marker
# ----------------------------------------------------------------------------
def code_sha1():
    h = hashlib.sha1()
    for f in CODE_FILES:
        with open(os.path.join(_HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def marker_valid(root=BATTERY_ROOT):
    p = os.path.join(root, MARKER_NAME)
    if not os.path.exists(p):
        return False, "missing"
    m = json.load(open(p))
    if m.get("verdict") != "PASS":
        return False, f"verdict={m.get('verdict')}"
    if m.get("code_sha1") != code_sha1():
        return False, "code changed since certification"
    return True, "ok"


def require_battery(step):
    ok, why = marker_valid()
    if not ok:
        raise SystemExit(f"[{step}] REFUSED: battery marker {why} ({BATTERY_ROOT}/{MARKER_NAME}); "
                         f"run `s39_regional_atoms.py battery` first")


# ----------------------------------------------------------------------------
# paths / registration
# ----------------------------------------------------------------------------
def out_dir(variant):
    from interrogation import io as iio
    return os.path.join(iio.out_dir(variant), OUT_NAME)


def load_codes_any(path):
    """scipy CSR from either a scipy save_npz file or the compact s36/s39b format (int16 indices, fp16 data)."""
    z = np.load(path)
    if "format" in z.files:
        return sparse.load_npz(path).tocsr()
    return sparse.csr_matrix((z["data"].astype(np.float32), z["indices"].astype(np.int32), z["indptr"].astype(np.int64)),
                             shape=tuple(int(x) for x in z["shape"]))


def registration(reg=None):
    """The atlas YAML supplies the machinery constants; the design note is the instrument."""
    reg = reg or load_registration()
    return {"dictionary": reg["dictionary"], "lattice": reg["lattice"],
            "capture_factors": reg["capture_factors"], "element_power": reg["element_power"],
            "torus_null": reg["torus_null"], "families": reg["families"], "language": reg["language"],
            "signature_frame": reg["signature_frame"], "layers": reg["layers"],
            "instrument": "v2/regional_features_design_note.md (REGISTERED 2026-09-05 22:30) S0 + motifs + channel A",
            "units": LAYERS_CLASS + ["lattice_1km_hotspots(Gi*)"], "class_power": CLASS_POWER,
            "hotspots": {"window_cells": HOTSPOT_WIN, "q_per_atom": HOTSPOT_Q, "field": "mean_resid"},
            "presence_rule": {"present_frac_of_corpus_incidence": PRESENT_FRAC,
                              "zone_specific_lt": RULE_SPECIFIC, "global_ge": RULE_GLOBAL},
            "alt_edges_m": ALT_EDGES,
            "motifs": {"top_members_per_class": MOTIF_TOP, "q": MOTIF_Q, "npmi_min": MOTIF_NPMI,
                       "npmi_in_minus_out_min": MOTIF_DELTA, "test": "hypergeometric co-occurrence (Veech 2013), BH within class"},
            "bootstrap": {"n": N_BOOT, "unit": "5-km blocks within the class (cells for block layers)"}}


# ----------------------------------------------------------------------------
# units
# ----------------------------------------------------------------------------
PLACE_UNITS = os.environ.get("PLACE_UNITS", "lattice")     # "lattice" (1-km comparison layer) | "partition" (ruling 2026-09-16)


def build_units(xy, rows, layer_cols, elev, out, cell_m=1000.0, meta_extra=None, place_units=None):
    """Frame -> cell/blocks/classes; cells; majority class per cell. Pure function of arrays.
    place_units="partition": the cell is the registered adaptive partition cell of the frame (v2/partition), gx/gy are
    the cell centroid in metres (no lattice), blocks are centroid blocks."""
    udir = os.path.join(out, "units"); os.makedirs(udir, exist_ok=True)
    place_units = place_units or PLACE_UNITS
    if place_units == "partition":
        sys.path.insert(0, os.path.join(REPO, "v2", "partition"))
        from partition import Partition
        P = Partition.load(); cid = np.asarray(P.frame_cell)[rows]
        assert (cid >= 0).all(), "frames without a partition cell"
        cpos = pd.Series(np.arange(len(P.cells)), index=P.cells.cell_id).reindex(cid).to_numpy(np.int64)
        gx = P.cells.cx.to_numpy()[cpos].astype(np.int64); gy = P.cells.cy.to_numpy()[cpos].astype(np.int64)
        b5 = ((gx // 5000) << 20) + (gy // 5000); b10 = ((gx // 10000) << 20) + (gy // 10000)
        cell_m = float("nan")
    else:
        gx, gy = cell_coords(xy, cell_m)
        cid = cell_key(gx, gy)
        b5 = block_key(xy, 5000.0); b10 = block_key(xy, 10000.0)
    alt = np.full(len(xy), -1, np.int64)
    ok = np.isfinite(elev)
    alt[ok] = np.digitize(elev[ok], ALT_EDGES)
    fu = pd.DataFrame({"row": rows.astype(np.int64), "cell": cid, "gx": gx, "gy": gy,
                       "block5": b5, "block10": b10, "alt_band": alt,
                       "elevation_m": elev.astype(np.float32)})
    for k, v in layer_cols.items():
        fu[k] = np.asarray(v, np.int64)
    cells, inv, n = np.unique(cid, return_inverse=True, return_counts=True)
    first = np.zeros(len(cells), np.int64); first[inv[::-1]] = np.arange(len(cid))[::-1]
    cdf = pd.DataFrame({"cell": cells, "gx": gx[first], "gy": gy[first], "n": n.astype(np.int64),
                        "powered": n >= 4,
                        "block5": b5[first].astype(np.int64) if place_units == "partition" else (gx[first] * cell_m // 5000).astype(np.int64) * (1 << 20) + (gy[first] * cell_m // 5000).astype(np.int64),
                        "block10": b10[first].astype(np.int64) if place_units == "partition" else (gx[first] * cell_m // 10000).astype(np.int64) * (1 << 20) + (gy[first] * cell_m // 10000).astype(np.int64)})
    cu = pd.DataFrame({"cell": cells, "gx": cdf.gx, "gy": cdf.gy, "block": cdf.block5,
                       "block5": cdf.block5, "block10": cdf.block10})
    for k in list(layer_cols) + ["alt_band"]:
        cu[k] = majority_per_cell(cid, fu[k].to_numpy(), cells)
    fu.to_parquet(os.path.join(udir, "frame_units.parquet"), index=False)
    cdf.to_parquet(os.path.join(out, "cells.parquet"), index=False)
    cu.to_parquet(os.path.join(udir, "cell_units.parquet"), index=False)
    meta = {"n_frames": int(len(fu)), "n_cells": int(len(cells)), "n_cells_powered": int((n >= 4).sum()),
            "place_units": place_units, "cell_m": cell_m,
            "class_columns": LAYERS_CLASS + LAYERS_BLOCK, "alt_edges_m": ALT_EDGES,
            "alt_assigned_frac": float(ok.mean()), **(meta_extra or {})}
    with open(os.path.join(udir, "units_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return fu, cdf, cu, meta


def step_units(variant, reg, out, force=False):
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    from element_atlas import ea03_units as EA03
    p = os.path.join(out, "units", "frame_units.parquet")
    if os.path.exists(p) and not force:
        log(STEP, f"units SKIP (exists) {p}"); return 0
    t0 = time.time()
    mask, prov = FP.train_selector(variant)
    rows = np.flatnonzero(mask)
    xy = iio.lv95(variant)[rows]
    zr, zmeta = EA03.zone_rungs(variant, reg, xy)
    ext, emeta = EA03.external_layers(variant, reg, rows)
    layer_cols = {"zone_k48": zr["zone_k48"], "canton": ext.get("canton", np.full(len(rows), -1)),
                  "biogeoregion": ext.get("biogeoregion", np.full(len(rows), -1))}
    elev = iio.geodata(["elevation_m"], variant)["elevation_m"].to_numpy(np.float64)[rows]
    fu, cdf, cu, meta = build_units(xy, rows, layer_cols, elev, out,
                                    cell_m=float(reg["lattice"]["cell_m"]),
                                    meta_extra={"selector_provenance": str(prov)[:400], "zones": zmeta,
                                                "layers": emeta, "variant": variant})
    log(STEP, f"units: {meta['n_frames']:,} frames, {meta['n_cells']:,} cells "
              f"({meta['n_cells_powered']:,} with >= 4 frames), zones assigned {zmeta['assigned_frac']:.3f}, "
              f"altitude assigned {meta['alt_assigned_frac']:.3f} ({time.time()-t0:.0f}s)")
    return 0


# ----------------------------------------------------------------------------
# fields
# ----------------------------------------------------------------------------
def elements_table(codes, variant, reg, feature_stats=None):
    """ea01-format elements.parquet from the selector-row codes (support + power; badges joined)."""
    N, M = codes.shape
    n_fire = np.bincount(codes.indices, minlength=M).astype(np.int64)
    s = np.bincount(codes.indices, weights=codes.data, minlength=M)
    mx = np.zeros(M, np.float32)
    if codes.nnz:
        np.maximum.at(mx, codes.indices, codes.data.astype(np.float32))
    el = pd.DataFrame({"element": [f"{variant}:a{i}" for i in range(M)], "atom": np.arange(M, dtype=np.int32),
                       "freq": (n_fire / max(N, 1)).astype(np.float32), "n_firing": n_fire,
                       "mean_act": (s / np.maximum(n_fire, 1)).astype(np.float32), "max_act": mx,
                       "dead": n_fire == 0})
    el["powered"] = el.n_firing >= int(reg["element_power"]["min_firing_frames"])
    el["sparse_element"] = ~el.powered
    el["nuisance_best_corr"] = np.float32(0.0); el["nuisance_best_cov"] = "n/a"; el["nuisance_suspect"] = False
    if feature_stats is not None and "feature" in feature_stats:
        fs = feature_stats.set_index("feature")
        for c in ("nuisance_best_corr", "nuisance_best_cov", "nuisance_suspect"):
            if c in fs:
                el[c] = fs[c].reindex(el.atom.to_numpy()).to_numpy()
    el["tier"] = "n/a"; el["tier_rank"] = np.int8(0); el["tier_basis"] = "s39 (no tiering)"
    el["seed_stability_unverified"] = True
    return el


def run_fields(codes, cid, X, names, out, reg, cells_expected):
    fdir = os.path.join(out, "fields"); os.makedirs(fdir, exist_ok=True)
    res = cell_fields(codes, cid, X, ridge=float(reg["capture_factors"].get("ridge", 1e-3)),
                      out=fdir, step=STEP)
    if not np.array_equal(res["cells"], cells_expected):
        raise SystemExit("[s39] cell order from cell_fields differs from cells.parquet")
    np.save(os.path.join(fdir, "capture_beta.npy"), res["beta"])
    np.save(os.path.join(fdir, "r2_within.npy"), res["r2_within"])
    np.save(os.path.join(fdir, "cell_n.npy"), res["n"])
    meta = {"n_cells": int(len(res["cells"])), "n_elements": int(codes.shape[1]),
            "design_columns": list(names), "shape": [int(len(res["cells"])), int(codes.shape[1])],
            "r2_within_median": float(np.median(res["r2_within"])),
            "fields": ["field_mean_raw", "field_incidence", "field_mean_resid"]}
    with open(os.path.join(fdir, "fields_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for k in ("mean_raw", "inc", "mean_resid"):
        try:
            res[k].flush()
        except Exception:
            pass
    return meta


def step_fields(variant, reg, out, force=False, codes_path=None, element_prefix=None):
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    from element_atlas import ea02_fields as EA02
    meta_p = os.path.join(out, "fields", "fields_meta.json")
    if os.path.exists(meta_p) and not force:
        log(STEP, f"fields SKIP (exists) {meta_p}"); return 0
    t0 = time.time()
    d = reg["dictionary"]
    stem = f"sae_{d['tag']}_m{d['dict_size']}_k{d['k']}"
    idir = os.path.join(iio.out_dir(variant), "interrogation")
    fu = pd.read_parquet(os.path.join(out, "units", "frame_units.parquet"), columns=["row", "cell"])
    rows = fu.row.to_numpy(); cid = fu.cell.to_numpy()
    mask, _ = FP.train_selector(variant)
    if not np.array_equal(np.flatnonzero(mask), rows):
        raise SystemExit("[s39] selector rows differ from units — rerun units")
    sel_p = os.path.join(out, "fields", "codes_selector.npz")
    if os.path.exists(sel_p):
        codes = sparse.load_npz(sel_p).tocsr()
        log(STEP, f"codes (selector rows) reloaded {codes.shape} nnz {codes.nnz:,}")
    else:
        full = load_codes_any(codes_path or os.path.join(idir, f"{stem}_codes.npz"))
        if full.shape[0] != mask.shape[0]:
            raise SystemExit(f"[s39] codes rows {full.shape[0]} != manifest {mask.shape[0]}")
        log(STEP, f"codes loaded {full.shape} nnz {full.nnz:,} ({time.time()-t0:.0f}s)")
        codes = full[rows]; del full
        os.makedirs(os.path.join(out, "fields"), exist_ok=True)
        sparse.save_npz(sel_p, codes, compressed=False)
        log(STEP, f"codes subset {codes.shape} nnz {codes.nnz:,} -> {sel_p} ({time.time()-t0:.0f}s)")
    fs_p = os.path.join(idir, f"{stem}_feature_stats.parquet")
    fs = pd.read_parquet(fs_p) if (os.path.exists(fs_p) and codes_path is None) else None
    el = elements_table(codes, element_prefix or variant, reg, fs)
    if codes_path is not None:                      # ViT-L region arm: join the region-SAE atom badges (seed stability first)
        ap_ = os.path.join(_HERE, "outputs_v2_vitl", "region_sae", "lattice8_vitl_m32768_k64_s0", "atoms.parquet")
        if os.path.exists(ap_):
            ra = pd.read_parquet(ap_)
            key = "atom" if "atom" in ra.columns else ra.columns[0]
            ra = ra.set_index(key)
            for c in [c for c in ra.columns if c in ("seed_stable", "layout", "nuisance_suspect", "nuisance_best_cov", "nuisance_best_corr", "position_badge")]:
                el[f"region_{c}" if c.startswith("nuisance") else c] = ra[c].reindex(el.atom.to_numpy()).to_numpy()
            if "seed_stable" in el.columns:
                el["seed_stability_unverified"] = False
                log(STEP, f"region atom badges joined: seed_stable {int(pd.Series(el.seed_stable).fillna(False).astype(bool).sum()):,} of {len(el):,} "
                          f"(PROVISIONAL: the region SAE ran 2 epochs; a refit awaits the user's ruling)")
    el.to_parquet(os.path.join(out, "elements.parquet"), index=False)
    log(STEP, f"elements: {int(el.powered.sum()):,} powered of {len(el):,} ({int(el.dead.sum()):,} dead)")
    # caption-frame codes for channel A (the identity-screened caption sample, selector rows only)
    fr = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign", "frames.parquet"),
                         columns=["image_uid", "row"])
    pos = np.searchsorted(rows, fr.row.to_numpy())
    pos = np.clip(pos, 0, len(rows) - 1)
    hit = rows[pos] == fr.row.to_numpy()
    sparse.save_npz(os.path.join(out, "fields", "caption_codes.npz"), codes[pos[hit]].tocsr())
    np.save(os.path.join(out, "fields", "caption_uids.npy"), fr.image_uid.to_numpy()[hit].astype(str))
    log(STEP, f"caption frames in selector: {int(hit.sum()):,} of {len(fr):,}")
    fac = EA02.capture_factors(variant, rows, reg)
    X, names = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"]))
    log(STEP, f"design {X.shape[1]} columns")
    cells = pd.read_parquet(os.path.join(out, "cells.parquet"), columns=["cell"]).cell.to_numpy()
    meta = run_fields(codes, cid, X, names, out, reg, cells)
    log(STEP, f"fields: {meta['n_cells']:,} cells x {meta['n_elements']:,} atoms; within-cell capture R2 "
              f"median {meta['r2_within_median']:.3f} ({time.time()-t0:.0f}s)")
    return 0


# ----------------------------------------------------------------------------
# membership (registered lift + torus null) + ecology statistics
# ----------------------------------------------------------------------------
def class_maps(cu, columns):
    out = []
    blk = cu.block5.to_numpy()
    for col in columns:
        raw = cu[col].to_numpy()
        ok = raw >= 0
        if not ok.any():
            continue
        labels, codes = np.unique(raw[ok], return_inverse=True)
        c = np.full(len(raw), -1, np.int32); c[ok] = codes.astype(np.int32)
        n_cells = np.bincount(codes, minlength=len(labels))
        n_blk = neff_blocks_per_class(c, blk)
        cp = CLASS_POWER.get(col, CLASS_POWER["default"])
        pw = (n_cells >= int(cp["min_cells"])) & (n_blk >= int(cp["min_blocks_5km"]))
        out.append({"name": col, "codes": c, "n_cls": int(len(labels)), "labels": labels.astype(np.int64),
                    "n_cells": n_cells, "n_blocks": n_blk, "powered": pw})
    return out


def ecology_stats(Finc, O0, offsets, layer_names, blk, seed, n_boot=N_BOOT):
    """Per class x atom on the incidence field (cells = sites):
    B_frame = mean incidence in class; B_cell = presence rate in class; A_g = B_frame / sum over the
    layer's classes (group-equalised specificity); IndVal_g = sqrt(A_g * B_cell) + block-bootstrap CI;
    phi_g (Tichy & Chytry 2006, equalised sizes); NPMI on cell presence (actual sizes)."""
    C = O0.shape[0]; n_cells, M = Finc.shape
    P = (Finc > 0).astype(np.float32)
    n_per = np.asarray(O0.sum(1)).ravel()
    S_inc = O0 @ Finc; S_pres = O0 @ P
    B_frame = S_inc / np.maximum(n_per, 1)[:, None]
    B_cell = S_pres / np.maximum(n_per, 1)[:, None]
    A_g = np.zeros_like(B_frame); phi = np.zeros_like(B_frame)
    for li in range(len(layer_names)):
        o0, o1 = offsets[li], offsets[li + 1]
        tot = B_frame[o0:o1].sum(0, keepdims=True)
        A_g[o0:o1] = B_frame[o0:o1] / np.maximum(tot, 1e-30)
        K = o1 - o0
        if K > 1:
            p_in = B_cell[o0:o1]
            p_out = (B_cell[o0:o1].sum(0, keepdims=True) - p_in) / (K - 1)
            pbar = (p_in + (K - 1) * p_out) / K
            phi[o0:o1] = (p_in - pbar) / np.sqrt(np.maximum(pbar * (1 - pbar) * (K - 1), 1e-12))
    indval = np.sqrt(np.clip(A_g * B_cell, 0, None))
    # NPMI on cell presence with actual sizes
    N_p = P.sum(0)[None, :]
    p_both = S_pres / n_cells; p_c = (n_per / n_cells)[:, None]; p_a = N_p / n_cells
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(np.maximum(p_both, 1e-30) / np.maximum(p_c * p_a, 1e-30))
        npmi = np.where(p_both > 0, pmi / np.maximum(-np.log(np.maximum(p_both, 1e-30)), 1e-12), -1.0)
    # block bootstrap of IndVal_g (target class resampled; the layer total held fixed)
    rng = np.random.default_rng(seed + 11)
    lo = np.full((C, M), np.nan, np.float32); hi = np.full((C, M), np.nan, np.float32)
    O0c = O0.tocsr()
    for li in range(len(layer_names)):
        o0, o1 = offsets[li], offsets[li + 1]
        tot = B_frame[o0:o1].sum(0)                               # M
        cell_boot = layer_names[li] in LAYERS_BLOCK
        for c in range(o0, o1):
            cells_c = O0c.getrow(c).indices
            if len(cells_c) < 2:
                continue
            units = cells_c if cell_boot else blk[cells_c]
            u, inv = np.unique(units, return_inverse=True)
            if len(u) < 2:
                continue
            draws = rng.integers(0, len(u), size=(n_boot, len(u)))
            cnt_u = np.zeros((n_boot, len(u)), np.float32)
            for i in range(n_boot):
                cnt_u[i] = np.bincount(draws[i], minlength=len(u))
            W = cnt_u[:, inv]                                      # n_boot x n_cells_c (weights)
            wsum = W.sum(1, keepdims=True)
            bf = (W @ Finc[cells_c]) / np.maximum(wsum, 1)
            bc = (W @ P[cells_c]) / np.maximum(wsum, 1)
            ag = bf / np.maximum(tot[None, :] - B_frame[c][None, :] + bf, 1e-30)
            iv = np.sqrt(np.clip(ag * bc, 0, None))
            lo[c] = np.quantile(iv, 0.025, axis=0); hi[c] = np.quantile(iv, 0.975, axis=0)
    return {"B_frame": B_frame, "B_cell": B_cell, "A_g": A_g, "indval": indval, "indval_lo": lo,
            "indval_hi": hi, "phi_g": phi, "npmi": npmi, "n_per": n_per}


def best_unions(B_frame, B_cell, n_per, offsets, layer_names, labels_per_layer, atoms, max_frac=0.5):
    """Greedy site-group combinations per atom x layer (De Caceres et al. 2010): classes ordered by
    B_frame; union of the top-j classes; IndVal_union = sqrt(A_union * B_union); best j <= max_frac*K."""
    rows = []
    for li, name in enumerate(layer_names):
        if name in LAYERS_BLOCK:
            continue
        o0, o1 = offsets[li], offsets[li + 1]; K = o1 - o0
        if K < 3:
            continue
        bf = B_frame[o0:o1].T; bc = B_cell[o0:o1].T; n = n_per[o0:o1]     # M x K
        order = np.argsort(-bf, axis=1)
        bf_s = np.take_along_axis(bf, order, 1); bc_s = np.take_along_axis(bc, order, 1)
        n_s = n[order]
        tot = np.maximum(bf.sum(1, keepdims=True), 1e-30)
        A_u = np.cumsum(bf_s, 1) / tot
        B_u = np.cumsum(bc_s * n_s, 1) / np.maximum(np.cumsum(n_s, 1), 1)
        iv = np.sqrt(np.clip(A_u * B_u, 0, None))
        jmax = max(1, int(np.floor(max_frac * K)))
        iv[:, jmax:] = -1
        j = iv.argmax(1)
        best = iv[np.arange(len(j)), j]
        labs = labels_per_layer[li]
        for a_i, atom in enumerate(atoms):
            members = [int(labs[k]) for k in order[a_i, :j[a_i] + 1]]
            rows.append({"atom": int(atom), "layer": name, "union_size": int(j[a_i] + 1),
                         "union_indval": float(best[a_i]), "single_indval": float(iv[a_i, 0]),
                         "union_labels": ",".join(map(str, members))})
    return pd.DataFrame(rows)


def run_membership(out, reg, n_perm=None, seed=None, step=STEP):
    t0 = time.time()
    el = pd.read_parquet(os.path.join(out, "elements.parquet"))
    cells = pd.read_parquet(os.path.join(out, "cells.parquet"))
    cu = pd.read_parquet(os.path.join(out, "units", "cell_units.parquet"))
    umeta = json.load(open(os.path.join(out, "units", "units_meta.json")))
    fdir = os.path.join(out, "fields")
    Fr = np.load(os.path.join(fdir, "field_mean_resid.npy"), mmap_mode="r")
    Fw = np.load(os.path.join(fdir, "field_mean_raw.npy"), mmap_mode="r")
    Fi = np.load(os.path.join(fdir, "field_incidence.npy"), mmap_mode="r")
    obs = cells.powered.to_numpy()
    ep = el.powered.to_numpy() & ~el.dead.to_numpy()
    eidx = np.flatnonzero(ep)
    F = np.ascontiguousarray(Fr[obs][:, eidx], dtype=np.float32)
    Fraw = np.ascontiguousarray(Fw[obs][:, eidx], dtype=np.float32)
    Finc = np.ascontiguousarray(Fi[obs][:, eidx], dtype=np.float32)
    layer_cols = [c for c in umeta["class_columns"] if c in cu.columns and c in LAYERS_CLASS]
    cms = class_maps(cu[obs].reset_index(drop=True), layer_cols)
    log(step, f"{len(eidx):,} powered atoms x {sum(m['n_cls'] for m in cms):,} classes in {len(cms)} layers "
              f"on {int(obs.sum()):,} observed cells")
    nl = reg["torus_null"]
    tn = TorusNull(cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs],
                   [(m["name"], m["codes"], m["n_cls"]) for m in cms],
                   n_perm=int(n_perm or nl["n_perm"]), seed=int(seed if seed is not None else nl["seed"]),
                   min_shift_m=float(nl["min_shift_m"]), cell_m=float(reg["lattice"]["cell_m"]),
                   min_kept_frac=float(nl.get("min_kept_frac", 0.5)), min_draws=int(nl.get("min_draws", 100)))
    pw_cls = np.concatenate([m["powered"] for m in cms])
    powered = np.broadcast_to(pw_cls[:, None], (tn.C, len(eidx)))
    res = tn.run(F, powered, step=step)
    O0 = tn.onehot()
    n_per = np.asarray(O0.sum(1)).ravel()
    mean_raw_c = (O0 @ Fraw) / np.maximum(n_per, 1)[:, None]
    inc_c = (O0 @ Finc) / np.maximum(n_per, 1)[:, None]
    g_raw = Fraw.mean(0); g_inc = Finc.mean(0)
    lift = log2_lift(mean_raw_c, g_raw[None, :])
    q = bh_q(res["p"].ravel()).reshape(res["p"].shape)
    fam = reg["families"]["geographic"]
    sig = np.isfinite(q) & (q <= float(fam["q"])) & (np.abs(lift) >= float(fam["effect_floor_log2_lift"]))
    log(step, f"null done ({time.time()-t0:.0f}s); ecology statistics ...")
    eco = ecology_stats(Finc, O0, tn.offsets, [m["name"] for m in cms], cu.block5.to_numpy()[obs],
                        seed=int(nl["seed"]))
    unions = best_unions(eco["B_frame"], eco["B_cell"], n_per, tn.offsets, [m["name"] for m in cms],
                         [m["labels"] for m in cms], el.atom.to_numpy()[eidx])
    unions.to_parquet(os.path.join(out, "unions.parquet"), index=False)
    present = inc_c >= PRESENT_FRAC * g_inc[None, :]
    rows = []
    for li, m in enumerate(cms):
        o0 = tn.offsets[li]
        for ci in range(m["n_cls"]):
            r = o0 + ci
            rows.append(pd.DataFrame({
                "atom": el.atom.to_numpy()[eidx], "layer": m["name"], "class_label": int(m["labels"][ci]),
                "n_cells": int(m["n_cells"][ci]), "n_blocks": int(m["n_blocks"][ci]),
                "class_powered": bool(m["powered"][ci]),
                "d_obs": res["d_obs"][r].astype(np.float32), "z": res["z"][r].astype(np.float32),
                "p": res["p"][r], "p_emp": res["p_emp"][r], "n_draws": res["n_draws"][r], "q": q[r],
                "log2_lift": lift[r].astype(np.float32),
                "mean_raw_in": mean_raw_c[r].astype(np.float32), "incidence_in": inc_c[r].astype(np.float32),
                "incidence_lift": np.log2((inc_c[r] + 1e-4) / (g_inc + 1e-4)).astype(np.float32),
                "present": present[r],
                "A_g": eco["A_g"][r].astype(np.float32), "B_frame": eco["B_frame"][r].astype(np.float32),
                "B_cell": eco["B_cell"][r].astype(np.float32), "indval_g": eco["indval"][r].astype(np.float32),
                "indval_lo": eco["indval_lo"][r], "indval_hi": eco["indval_hi"][r],
                "phi_g": eco["phi_g"][r].astype(np.float32), "npmi_cell": eco["npmi"][r].astype(np.float32),
                "member": sig[r]}))
    mem = pd.concat(rows, ignore_index=True)
    mem.to_parquet(os.path.join(out, "membership.parquet"), index=False)
    meta = {"n_atoms_tested": int(len(eidx)), "n_pairs_in_family": int(np.isfinite(res["p"]).sum()),
            "n_members": int(sig.sum()), "n_atoms_with_member": int(sig.any(0).sum()),
            "null": {"n_perm": tn.n_perm, "n_pool": res["n_pool"], "p_floor": res["floor"],
                     "n_gpd_pairs": res["n_gpd_pairs"], "min_shift_cells": tn.min_shift_cells, "grid": [tn.W, tn.H]},
            "layers": [{"name": m["name"], "n_classes": m["n_cls"], "n_powered": int(m["powered"].sum()),
                        "n_members": int(sig[tn.offsets[i]:tn.offsets[i + 1]].sum())} for i, m in enumerate(cms)],
            "family": fam, "class_power": CLASS_POWER, "present_rule": PRESENT_FRAC,
            "bootstrap": {"n": N_BOOT}, "seconds": time.time() - t0}
    with open(os.path.join(out, "membership_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(step, f"family {meta['n_pairs_in_family']:,} pairs; members {meta['n_members']:,} over "
              f"{meta['n_atoms_with_member']:,} atoms; p-floor {res['floor']:.2e} ({meta['seconds']:.0f}s)")
    return meta


def step_membership(variant, reg, out, force=False, n_perm=None):
    p = os.path.join(out, "membership.parquet")
    if os.path.exists(p) and not force:
        log(STEP, f"membership SKIP (exists) {p}"); return 0
    require_battery("membership")
    run_membership(out, reg, n_perm=n_perm)
    return 0


# ----------------------------------------------------------------------------
# classify: presence rule per atom x layer; 1-km characterization per atom
# ----------------------------------------------------------------------------
def morans_i_gini(F, gx, gy, chunk=256):
    """Global Moran's I (rook contiguity on the 1-km lattice, observed cells) and Gini per atom."""
    gx = gx - gx.min(); gy = gy - gy.min()
    W, H = int(gx.max()) + 1, int(gy.max()) + 1
    n, M = F.shape
    mI = np.full(M, np.nan, np.float32); gini = np.full(M, np.nan, np.float32)
    occ = np.zeros((W, H), bool); occ[gx, gy] = True
    # neighbour pairs (each unordered pair once)
    pairs = []
    for dx, dy in ((1, 0), (0, 1)):
        a = occ[:W - dx, :H - dy] & occ[dx:, dy:]
        ia, ja = np.nonzero(a)
        pairs.append((ia, ja, ia + dx, ja + dy))
    idx = np.full((W, H), -1, np.int64); idx[gx, gy] = np.arange(n)
    i_all = np.concatenate([idx[p[0], p[1]] for p in pairs]); j_all = np.concatenate([idx[p[2], p[3]] for p in pairs])
    S0 = 2.0 * len(i_all)
    for a0 in range(0, M, chunk):
        a1 = min(a0 + chunk, M)
        X = np.asarray(F[:, a0:a1], np.float64)
        Xc = X - X.mean(0, keepdims=True)
        num = 2.0 * (Xc[i_all] * Xc[j_all]).sum(0)
        den = (Xc ** 2).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mI[a0:a1] = np.where(den > 0, (n / S0) * num / den, np.nan)
        Xs = np.sort(np.clip(X, 0, None), axis=0)
        cum = np.cumsum(Xs, 0)
        tot = cum[-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            g = 1.0 - 2.0 * (cum.sum(0) / np.maximum(tot, 1e-30)) / n + 1.0 / n
            gini[a0:a1] = np.where(tot > 0, g, np.nan)
    return mI, gini


def hotspots(F, gx, gy, win=HOTSPOT_WIN, chunk=128):
    """Getis-Ord Gi* per cell x atom on the observed lattice (uniform win x win window incl. self);
    z under the spatial-randomness null; BH q per atom over cells. Returns z (n x M fp16), n_hot per
    atom, hot fraction, top hot cells."""
    from scipy.ndimage import uniform_filter
    gx = gx - gx.min(); gy = gy - gy.min()
    W, H = int(gx.max()) + 1, int(gy.max()) + 1
    n, M = F.shape
    occ = np.zeros((W, H), np.float32); occ[gx, gy] = 1.0
    cnt = uniform_filter(occ, size=win, mode="constant") * win * win       # neighbours observed (incl. self)
    Wi = cnt[gx, gy]
    z_all = np.zeros((n, M), np.float16)
    n_hot = np.zeros(M, np.int64); top = []
    for a0 in range(0, M, chunk):
        a1 = min(a0 + chunk, M)
        X = np.asarray(F[:, a0:a1], np.float64)
        xbar = X.mean(0); S = X.std(0, ddof=1)
        G = np.zeros((W, H, a1 - a0), np.float64); G[gx, gy] = X
        Ssum = uniform_filter(G, size=(win, win, 1), mode="constant") * win * win
        num = Ssum[gx, gy] - xbar[None, :] * Wi[:, None]
        den = S[None, :] * np.sqrt(np.maximum((n * Wi[:, None] - Wi[:, None] ** 2) / (n - 1), 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(den > 0, num / den, 0.0)
        z_all[:, a0:a1] = z.astype(np.float16)
        from scipy.stats import norm
        p = 2 * norm.sf(np.abs(z))
        for j in range(a1 - a0):
            q = bh_q(p[:, j])
            hot = (q <= HOTSPOT_Q) & (z[:, j] > 0)
            n_hot[a0 + j] = int(hot.sum())
            top.append(np.argsort(-z[:, j])[:20])
    return z_all, n_hot, top


def run_classify(out, step=STEP):
    t0 = time.time()
    mem = pd.read_parquet(os.path.join(out, "membership.parquet"))
    el = pd.read_parquet(os.path.join(out, "elements.parquet"))
    cells = pd.read_parquet(os.path.join(out, "cells.parquet"))
    pw = mem[mem.class_powered]
    g = pw.groupby(["atom", "layer"])
    per = g.agg(n_classes=("class_label", "size"), n_member=("member", "sum"), n_present=("present", "sum"),
                n_member_pos=("log2_lift", lambda s: int(((s >= 0.5) & pw.loc[s.index, "member"]).sum())),
                max_indval=("indval_g", "max"), max_z=("z", "max"), max_lift=("log2_lift", "max")).reset_index()
    top = pw.loc[pw.groupby(["atom", "layer"]).indval_g.idxmax(), ["atom", "layer", "class_label", "indval_g"]]
    top = top.rename(columns={"class_label": "top_class_by_indval", "indval_g": "top_indval"})
    per = per.merge(top, on=["atom", "layer"], how="left")
    per["frac_present"] = per.n_present / per.n_classes
    cls = np.where(per.n_member_pos == 0, "unstructured",
                   np.where(per.frac_present < RULE_SPECIFIC, "zone-specific",
                            np.where(per.frac_present >= RULE_GLOBAL, "global-enriched", "shared-enriched")))
    per["geo_class"] = cls
    per.to_parquet(os.path.join(out, "atom_layer_class.parquet"), index=False)
    # 1-km characterization on the residual field over observed cells
    obs = cells.powered.to_numpy()
    eidx = np.flatnonzero(el.powered.to_numpy() & ~el.dead.to_numpy())
    Fr = np.load(os.path.join(out, "fields", "field_mean_resid.npy"), mmap_mode="r")
    Fi = np.load(os.path.join(out, "fields", "field_incidence.npy"), mmap_mode="r")
    F = np.ascontiguousarray(Fr[obs][:, eidx], np.float32)
    Finc = np.ascontiguousarray(Fi[obs][:, eidx], np.float32)
    mI, _ = morans_i_gini(F, cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs])
    _, gini = morans_i_gini(Finc, cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs])
    topk = np.argsort(-F, axis=0)[:20].T                       # M x 20 cell positions
    cell_ids = cells.cell.to_numpy()[obs]
    z_hot, n_hot, top_hot = hotspots(F, cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs])
    np.save(os.path.join(out, "fields", "hotspot_z.npy"), z_hot)
    geo = pd.DataFrame({"atom": el.atom.to_numpy()[eidx], "morans_i_resid": mI, "gini_incidence": gini,
                        "n_hot_cells": n_hot, "hot_frac": (n_hot / max(int(obs.sum()), 1)).astype(np.float32),
                        "top_cells_resid": [",".join(map(str, cell_ids[r])) for r in topk],
                        "top_hot_cells": [",".join(map(str, cell_ids[r])) for r in top_hot]})
    for layer in per.layer.unique():
        sub = per[per.layer == layer].set_index("atom").geo_class
        geo[f"class_{layer}"] = sub.reindex(geo.atom.to_numpy()).fillna("untested").to_numpy()
    geo.to_parquet(os.path.join(out, "atoms_geography.parquet"), index=False)
    summary = {layer: per[per.layer == layer].geo_class.value_counts().to_dict() for layer in per.layer.unique()}
    with open(os.path.join(out, "classify_meta.json"), "w") as f:
        json.dump({"summary": summary, "rule": {"present_frac": PRESENT_FRAC, "specific_lt": RULE_SPECIFIC,
                                                "global_ge": RULE_GLOBAL}, "seconds": time.time() - t0}, f, indent=1)
    log(step, f"classify: {json.dumps(summary)} ({time.time()-t0:.0f}s)")
    return summary


def step_classify(variant, reg, out, force=False):
    p = os.path.join(out, "atoms_geography.parquet")
    if os.path.exists(p) and not force:
        log(STEP, f"classify SKIP (exists) {p}"); return 0
    require_battery("classify")
    run_classify(out)
    return 0


# ----------------------------------------------------------------------------
# motifs: co-activation among member atoms within each class's frames
# ----------------------------------------------------------------------------
def cofire_stats(B_in, B_all, n_in, n_all):
    """B_in: (n_in x m) binary CSR of the class frames; B_all: corpus totals for the same atoms.
    Returns pair table with hypergeometric p (observed co-firing >= k), NPMI in class and in the
    rest of the corpus."""
    from scipy.stats import hypergeom
    C_in = (B_in.T @ B_in).toarray().astype(np.float64)
    n_i = np.diag(C_in).copy()
    C_out = B_all - C_in
    n_i_out = np.diag(C_out).copy(); n_out = n_all - n_in
    iu = np.triu_indices(len(n_i), 1)
    k = C_in[iu]; a = n_i[iu[0]]; b = n_i[iu[1]]
    ok = (a > 0) & (b > 0)
    p = np.ones(len(k))
    if ok.any():
        p[ok] = hypergeom.sf(k[ok] - 1, n_in, a[ok], b[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        pin = k / max(n_in, 1); pa = a / max(n_in, 1); pb = b / max(n_in, 1)
        npmi_in = np.where(pin > 0, np.log(pin / np.maximum(pa * pb, 1e-30)) / np.maximum(-np.log(np.maximum(pin, 1e-30)), 1e-12), -1.0)
        ko = C_out[iu]; ao = n_i_out[iu[0]]; bo = n_i_out[iu[1]]
        po = ko / max(n_out, 1); pao = ao / max(n_out, 1); pbo = bo / max(n_out, 1)
        npmi_out = np.where(po > 0, np.log(po / np.maximum(pao * pbo, 1e-30)) / np.maximum(-np.log(np.maximum(po, 1e-30)), 1e-12), -1.0)
    return iu, k, a, b, p, npmi_in, npmi_out


def run_motifs(out, codes, fu, step=STEP, layers=None):
    """codes: CSR (selector rows x M) in units order (fu row order)."""
    t0 = time.time()
    mem = pd.read_parquet(os.path.join(out, "membership.parquet"))
    layers = layers or [l for l in LAYERS_CLASS if l in fu.columns]
    rows_out = []
    n_all = codes.shape[0]
    Bpos = codes.copy(); Bpos.data[:] = 1.0
    col_n = np.asarray(Bpos.sum(0)).ravel()
    for layer in layers:
        lab = fu[layer].to_numpy()
        m_l = mem[(mem.layer == layer) & mem.member & (mem.log2_lift >= 0.5) & mem.class_powered]
        if not len(m_l):
            continue
        atoms_union = np.unique(m_l.atom.to_numpy())
        Bu = Bpos[:, atoms_union].tocsc().tocsr()
        C_all = (Bu.T @ Bu).toarray().astype(np.float64)
        order = np.argsort(lab, kind="stable"); ls = lab[order]
        labs, start, cnt = np.unique(ls, return_index=True, return_counts=True)
        Bs = Bu[order]
        pos_in_union = {int(a): i for i, a in enumerate(atoms_union)}
        for L, s0, c in zip(labs, start, cnt):
            if L < 0:
                continue
            sub = m_l[m_l.class_label == L].sort_values("z", ascending=False).head(MOTIF_TOP)
            if len(sub) < 2:
                continue
            ai = np.array([pos_in_union[int(a)] for a in sub.atom.to_numpy()])
            B_in = Bs[s0:s0 + c][:, ai]
            iu, k, a, b, p, npmi_in, npmi_out = cofire_stats(B_in, C_all[np.ix_(ai, ai)], int(c), n_all)
            q = bh_q(p)
            keep = (q <= MOTIF_Q) & (npmi_in >= MOTIF_NPMI)
            if not keep.any():
                continue
            at = sub.atom.to_numpy()
            rows_out.append(pd.DataFrame({
                "layer": layer, "class_label": int(L), "n_frames": int(c),
                "atom_i": at[iu[0][keep]], "atom_j": at[iu[1][keep]],
                "n_i": a[keep].astype(np.int64), "n_j": b[keep].astype(np.int64), "n_both": k[keep].astype(np.int64),
                "p": p[keep], "q": q[keep], "npmi_in": npmi_in[keep].astype(np.float32),
                "npmi_out": npmi_out[keep].astype(np.float32),
                "specific": (npmi_in[keep] - npmi_out[keep]) >= MOTIF_DELTA}))
        log(step, f"motifs: layer {layer} done ({time.time()-t0:.0f}s)")
    mot = pd.concat(rows_out, ignore_index=True) if rows_out else pd.DataFrame(
        columns=["layer", "class_label", "n_frames", "atom_i", "atom_j", "n_i", "n_j", "n_both", "p", "q",
                 "npmi_in", "npmi_out", "specific"])
    mot.to_parquet(os.path.join(out, "motifs.parquet"), index=False)
    # motif SETS = connected components of the class-specific pair graph (size >= 3 reported)
    sets = []
    for (layer, L), g in mot[mot.specific].groupby(["layer", "class_label"]):
        nodes = np.unique(np.concatenate([g.atom_i.to_numpy(), g.atom_j.to_numpy()]))
        idx = {int(a): i for i, a in enumerate(nodes)}
        A = sparse.coo_matrix((np.ones(len(g)), ([idx[int(a)] for a in g.atom_i], [idx[int(b)] for b in g.atom_j])),
                              shape=(len(nodes), len(nodes)))
        ncomp, labels = sparse.csgraph.connected_components(A, directed=False)
        for ci in range(ncomp):
            memb = nodes[labels == ci]
            if len(memb) >= 3:
                sets.append({"layer": layer, "class_label": int(L), "size": int(len(memb)),
                             "atoms": ",".join(map(str, memb.tolist()))})
    pd.DataFrame(sets, columns=["layer", "class_label", "size", "atoms"]).to_parquet(
        os.path.join(out, "motif_sets.parquet"), index=False)
    meta = {"n_pairs": int(len(mot)), "n_specific_pairs": int(mot.specific.sum()) if len(mot) else 0,
            "n_sets": len(sets), "cutoffs": {"q": MOTIF_Q, "npmi_min": MOTIF_NPMI, "delta_min": MOTIF_DELTA,
                                             "top_members": MOTIF_TOP}, "seconds": time.time() - t0}
    with open(os.path.join(out, "motifs_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(step, f"motifs: {meta['n_pairs']:,} significant pairs, {meta['n_specific_pairs']:,} class-specific, "
              f"{meta['n_sets']} sets ({meta['seconds']:.0f}s)")
    return meta


def step_motifs(variant, reg, out, force=False):
    p = os.path.join(out, "motifs.parquet")
    if os.path.exists(p) and not force:
        log(STEP, f"motifs SKIP (exists) {p}"); return 0
    require_battery("motifs")
    codes = sparse.load_npz(os.path.join(out, "fields", "codes_selector.npz")).tocsr()
    fu = pd.read_parquet(os.path.join(out, "units", "frame_units.parquet"))
    run_motifs(out, codes, fu)
    return 0


# ----------------------------------------------------------------------------
# terms (channel A: Fightin'-Words on the Ø captions; ea05 verbatim)
# ----------------------------------------------------------------------------
TERMS_MAX_ATOMS = 8000      # channel A budget (~3.4 s per atom): geographic members first, by max |z|


def step_terms(variant, reg, out, force=False, n_perm=None, limit=None, max_atoms=TERMS_MAX_ATOMS, extra_store=None):
    """Channel A (ea05 verbatim) for the atoms that are geographic MEMBERS somewhere (ruling step 4: term
    labels for enriched atoms) — the ViT-L region dictionary makes every atom caption-eligible, so the family
    is restricted to positive members ranked by max z and capped at `max_atoms`; the other atoms' caption
    columns are zeroed so ea05 never tests them (recorded in terms_scope.json)."""
    from element_atlas import ea05_language as EA05
    p = os.path.join(out, "language.parquet")
    if os.path.exists(p) and not force:
        log(STEP, f"terms SKIP (exists) {p}"); return 0
    require_battery("terms")
    codes = sparse.load_npz(os.path.join(out, "fields", "caption_codes.npz")).tocsc()
    uids = np.load(os.path.join(out, "fields", "caption_uids.npy"), allow_pickle=True).astype(str)
    cache = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign", "caption_terms_cache.parquet"))
    fr_all = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign", "frames.parquet"))
    L = reg["families"]["language"]
    scope_extra = None
    # opt-in union with targeted caption stores (pipeline contract 2026-09-06; comma-separated list since 2026-09-15 so the
    # lineage-atom pass store `targeted/fd_atoms` joins beside `targeted/regional_atoms`; frames already present — main
    # campaign or an earlier store — are never double-counted)
    scope_extra = [] if extra_store else None
    for extra_store in ([x for x in extra_store.split(",") if x] if extra_store else []):
        marker = os.path.join(extra_store, "TARGETED_CAPTIONS_DONE.marker")
        if not os.path.exists(marker):
            raise SystemExit(f"[s39] REFUSED: {marker} missing — the targeted caption store is not complete")
        fr_x = pd.read_parquet(os.path.join(extra_store, "frames.parquet"))
        cache_x = pd.read_parquet(os.path.join(extra_store, "caption_terms_cache.parquet"))
        fr_x = fr_x[~fr_x.image_uid.astype(str).isin(set(uids))]          # never double-count a main-campaign frame
        fu = pd.read_parquet(os.path.join(out, "units", "frame_units.parquet"), columns=["row"])
        rows = fu.row.to_numpy()
        pos = np.searchsorted(rows, fr_x.row.to_numpy()); pos = np.clip(pos, 0, len(rows) - 1)
        hit = rows[pos] == fr_x.row.to_numpy()
        fr_x = fr_x[hit]; pos = pos[hit]
        sel = sparse.load_npz(os.path.join(out, "fields", "codes_selector.npz")).tocsr()
        codes = sparse.vstack([codes.tocsr(), sel[pos]]).tocsc(); del sel
        uids = np.concatenate([uids, fr_x.image_uid.astype(str).to_numpy()])
        cache_x = cache_x[cache_x.image_uid.astype(str).isin(set(fr_x.image_uid.astype(str)))]
        cache = pd.concat([cache, cache_x], ignore_index=True)
        fr_all = pd.concat([fr_all, fr_x[[c for c in fr_all.columns if c in fr_x.columns]]], ignore_index=True)
        scope_extra.append({"store": extra_store, "n_extra_frames": int(len(fr_x)), "n_extra_caption_rows": int(len(cache_x))})
        log(STEP, f"terms: targeted store joined — {len(fr_x):,} extra frames ({os.path.basename(extra_store)})")
    fr = fr_all.drop_duplicates("image_uid").set_index("image_uid").reindex(uids)
    strata_cols = [fr[c].astype(str).to_numpy() for c in L["match_strata"]]
    mem = pd.read_parquet(os.path.join(out, "membership.parquet"), columns=["atom", "member", "log2_lift", "z"])
    pos = mem[mem.member & (mem.log2_lift >= 0.5)]
    rank = pos.groupby("atom").z.max().sort_values(ascending=False)
    chosen = rank.index.to_numpy()[:max_atoms]
    keep = np.zeros(codes.shape[1], bool); keep[chosen] = True
    D = sparse.diags(keep.astype(np.float32))
    codes_m = (codes @ D).tocsc()
    with open(os.path.join(out, "terms_scope.json"), "w") as f:
        json.dump({"rule": "atoms with >= 1 positive geographic member, ranked by max z, capped", "max_atoms": int(max_atoms),
                   "n_member_atoms": int(len(rank)), "n_tested_scope": int(len(chosen)), "n_caption_frames": int(codes.shape[0]),
                   "extra_store": scope_extra,
                   "n_caption_eligible_before": int((np.diff(codes.indptr) >= int(L["min_positives"])).sum())}, f, indent=1)
    log(STEP, f"terms scope: {len(chosen):,} member atoms of {len(rank):,} (cap {max_atoms:,})")
    return EA05.run(variant, reg, force=force, adir=out, inputs=(codes_m, uids, cache, strata_cols), n_perm=n_perm,
                    limit=limit, battery_mode=True, min_family_positives=int(L["min_positives"]))


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def step_report(variant, reg, out, force=False):
    t0 = time.time()
    mem = pd.read_parquet(os.path.join(out, "membership.parquet"))
    per = pd.read_parquet(os.path.join(out, "atom_layer_class.parquet"))
    geo = pd.read_parquet(os.path.join(out, "atoms_geography.parquet"))
    mmeta = json.load(open(os.path.join(out, "membership_meta.json")))
    terms = None
    tp = os.path.join(out, "terms.parquet")
    if os.path.exists(tp):
        terms = pd.read_parquet(tp)
    mot_p = os.path.join(out, "motifs_meta.json")
    mot = json.load(open(mot_p)) if os.path.exists(mot_p) else {}
    lines = [f"# s39 regional atoms — {variant} ({time.strftime('%F %H:%M')})", "",
             f"Instrument: {registration(reg)['instrument']}. Characterization; thresholds are display cut-offs.", "",
             f"Atoms tested {mmeta['n_atoms_tested']:,}; family {mmeta['n_pairs_in_family']:,} pairs; members "
             f"{mmeta['n_members']:,} over {mmeta['n_atoms_with_member']:,} atoms; torus draws {mmeta['null']['n_perm']}, "
             f"p-floor {mmeta['null']['p_floor']:.2e}, GPD pairs {mmeta['null']['n_gpd_pairs']:,}.", "",
             "## Per layer: classes, powered, members, and the presence-rule classes of atoms", ""]
    for L in mmeta["layers"]:
        s = per[per.layer == L["name"]].geo_class.value_counts().to_dict()
        lines.append(f"- **{L['name']}**: {L['n_classes']} classes ({L['n_powered']} powered), {L['n_members']:,} member pairs; "
                     f"atoms: {', '.join(f'{k} {v:,}' for k, v in sorted(s.items()))}")
    lines += ["", "## Zone-specific atoms per joint zone (top by IndVal_g; terms = channel A consensus, verbatim)", ""]
    zs = per[(per.layer == "zone_k48") & (per.geo_class == "zone-specific")]
    m48 = mem[(mem.layer == "zone_k48") & mem.member & (mem.log2_lift >= 0.5)]
    m48 = m48[m48.atom.isin(zs.atom)]
    tt = {}
    if terms is not None and len(terms):
        tcol = "term" if "term" in terms.columns else terms.columns[1]
        zcol = "z_consensus" if "z_consensus" in terms.columns else terms.columns[-1]
        for a, g in terms.groupby("atom" if "atom" in terms.columns else "element"):
            tt[a] = ", ".join(map(str, g.sort_values(zcol, ascending=False)[tcol].head(5).tolist()))
    for L, g in m48.groupby("class_label"):
        g = g.sort_values("indval_g", ascending=False).head(8)
        items = [f"a{int(r.atom)} (IndVal {r.indval_g:.2f} [{r.indval_lo:.2f},{r.indval_hi:.2f}], A {r.A_g:.2f}, "
                 f"lift {r.log2_lift:.2f}, z {r.z:.1f}{'; ' + tt[int(r.atom)] if int(r.atom) in tt else ''})"
                 for r in g.itertuples()]
        lines.append(f"- zone {int(L)} ({int(g.n_cells.iloc[0])} cells): " + "; ".join(items))
    lines += ["", f"## Motifs: {mot.get('n_pairs', 0):,} significant co-firing pairs, {mot.get('n_specific_pairs', 0):,} "
              f"class-specific, {mot.get('n_sets', 0)} sets of >= 3 atoms", "",
              f"Moran's I of the residual field, median over atoms: {np.nanmedian(geo.morans_i_resid):.3f}; "
              f"Gini of incidence, median: {np.nanmedian(geo.gini_incidence):.3f}", ""]
    with open(os.path.join(out, "regional_atoms_report.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out, "regional_atoms_report.json"), "w") as f:
        json.dump({"membership": mmeta, "classify": {l: per[per.layer == l].geo_class.value_counts().to_dict()
                                                     for l in per.layer.unique()}, "motifs": mot,
                   "seconds": time.time() - t0}, f, indent=1, default=str)
    log(STEP, f"report -> {out}/regional_atoms_report.md")
    return 0


# ----------------------------------------------------------------------------
# battery (synthetic; certifies the whole chain on planted truth)
# ----------------------------------------------------------------------------
def synth_generate(rng, W=300, H=200, mean_frames=6, n_planted=20, n_weak=8, n_conf=8, n_null=40,
                   n_global=5, n_hub=3, n_union=5, n_alt=5, n_motif=3):
    from scipy.ndimage import gaussian_filter
    from element_atlas.ea_battery import voronoi_classes
    gx_c, gy_c = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    n_per = np.maximum(rng.poisson(mean_frames, (W, H)), 1)
    gx = np.repeat(gx_c.ravel(), n_per.ravel()); gy = np.repeat(gy_c.ravel(), n_per.ravel())
    N = len(gx)
    xy = np.c_[(gx + rng.uniform(0, 1, N)) * 1000.0 + 2_480_000, (gy + rng.uniform(0, 1, N)) * 1000.0 + 1_070_000]
    elev_f = gaussian_filter(rng.normal(size=(W, H)), 8.0)
    # rank-transform the smooth field so every altitude band holds 4-19 % of the map (a band covering half
    # the map loses its torus draws by the registered min_draws rule; a 40-cell band is not class-powered —
    # both are generator artefacts, not instrument behaviour)
    elev_u = np.argsort(np.argsort(elev_f.ravel())).reshape(W, H) / (W * H - 1)
    elev = 300 + 2100 * elev_u[gx, gy] + rng.normal(0, 20, N)
    layers = {"zone_k48": voronoi_classes(W, H, 40, rng), "canton": voronoi_classes(W, H, 20, rng),
              "biogeoregion": voronoi_classes(W, H, 6, rng)}
    frame_cls = {k: v[gx, gy] for k, v in layers.items()}
    alt = np.digitize(elev, ALT_EDGES)
    src_p = rng.dirichlet(np.ones(3) * 0.7, size=20)
    cum = np.cumsum(src_p, 1)
    src = (rng.uniform(size=N)[:, None] > cum[frame_cls["canton"]]).sum(1).astype(np.int64)
    month = rng.integers(1, 13, N)
    kinds, truth = [], []
    rates = []
    def add(kind, r, t):
        kinds.append(kind); rates.append(r.astype(np.float32)); truth.append(t)
    lnames = ["zone_k48", "canton", "biogeoregion"]
    for e in range(n_planted + n_weak):
        ln = lnames[e % 3]; cls = (e // 3) % (layers[ln].max() + 1)
        r = np.full(N, 0.05); r[frame_cls[ln] == cls] += 0.35 if e < n_planted else 0.08
        add("planted" if e < n_planted else "weak", r, (ln, int(cls)))
    for e in range(n_conf):
        r = np.full(N, 0.05); r[src == 1] += 0.40; add("confound", r, ("source", 1))
    for e in range(n_null):
        f = gaussian_filter(rng.normal(size=(W, H)), 5.0); f = f / f.std()
        add("null", 0.08 * np.clip(1 + 0.6 * f[gx, gy], 0.1, None), ("null", -1))
    for e in range(n_global):
        add("global", np.full(N, 0.5), ("global", -1))
    for e in range(n_hub):
        add("hub", np.full(N, 0.97), ("hub", -1))
    K48 = layers["zone_k48"].max() + 1
    for e in range(n_union):
        cls = rng.choice(K48, 3, replace=False)
        r = np.full(N, 0.05); r[np.isin(frame_cls["zone_k48"], cls)] += 0.35
        add("union", r, ("zone_k48", tuple(sorted(int(c) for c in cls))))
    for e in range(n_alt):
        band = int(rng.integers(1, len(ALT_EDGES)))      # bands 1..6 (the two extreme bands are the smallest)
        r = np.full(N, 0.05); r[alt == band] += 0.35; add("altitude", r, ("alt_band", band))
    M0 = len(kinds)
    for e in range(n_motif):                    # pair (M0+2e, M0+2e+1): independent base 0.10 everywhere,
        cls = int(rng.integers(0, 20))          # co-fire jointly (rate 0.35) only inside one canton
        add("motif", np.full(N, 0.10), ("canton", cls)); add("motif", np.full(N, 0.10), ("canton", cls))
    M = len(kinds)
    rate = np.stack(rates, 1)
    fire = rng.uniform(size=(N, M)) < rate
    for e in range(n_motif):
        i = M0 + 2 * e; cls = truth[i][1]
        joint = (frame_cls["canton"] == cls) & (rng.uniform(size=N) < 0.35)
        fire[joint, i] = True; fire[joint, i + 1] = True
    mag = rng.lognormal(0.0, 0.4, size=(N, M)).astype(np.float32)
    codes = sparse.csr_matrix(np.where(fire, mag, 0).astype(np.float32))
    return dict(N=N, M=M, xy=xy, gx=gx, gy=gy, elev=elev, frame_cls=frame_cls, src=src, month=month,
                codes=codes, kinds=np.array(kinds), truth=truth)


def run_battery(n_perm=200, lang_perm=60, seed=20260905, keep=False):
    from element_atlas import ea05_language as EA05
    from element_atlas.ea_battery import captions as synth_captions
    t0 = time.time()
    rng = np.random.default_rng(seed)
    reg = registration()
    reg = json.loads(json.dumps(reg))
    reg["torus_null"]["n_perm"] = n_perm
    reg["families"]["language"]["n_perm"] = lang_perm
    reg["families"]["language"]["match_strata"] = ["zone_k39", "source"]
    reg["element_power"]["min_firing_frames"] = 200
    root = BATTERY_ROOT
    if os.path.exists(root) and not keep:
        shutil.rmtree(root)
    os.makedirs(root, exist_ok=True)
    S = synth_generate(rng)
    N, M = S["N"], S["M"]
    log("s39-battery", f"synthetic corpus N={N:,} frames, M={M} atoms: " +
        ", ".join(f"{k} {int((S['kinds'] == k).sum())}" for k in dict.fromkeys(S["kinds"])))
    rows = np.arange(N)
    fu, cdf, cu, umeta = build_units(S["xy"], rows, {k: S["frame_cls"][k] for k in ("zone_k48", "canton", "biogeoregion")},
                                     S["elev"], root)
    # elements + fields (capture design from the synthetic source/month)
    el = elements_table(S["codes"], "syn", reg)
    el.to_parquet(os.path.join(root, "elements.parquet"), index=False)
    fac = {"source": S["src"].astype(str), "capture_month": S["month"].astype(str)}
    X, names = capture_design(fac, max_levels=12)
    run_fields(S["codes"], fu.cell.to_numpy(), X, names, root, reg, cdf.cell.to_numpy())
    sparse.save_npz(os.path.join(root, "fields", "codes_selector.npz"), S["codes"], compressed=False)
    # captions for channel A: 6,000 frames, planted terms for the planted atoms
    cap_idx = np.sort(rng.choice(N, 6000, replace=False))
    S2 = dict(S); S2["n_planted"] = int((S["kinds"] == "planted").sum())
    models = ["m0", "m1", "m2"]
    cache = synth_captions(rng, S2, cap_idx, models)
    uids = np.array([f"u{i}" for i in cap_idx])
    strata_cols = [S["frame_cls"]["canton"][cap_idx].astype(str), S["src"][cap_idx].astype(str)]
    reg["language"]["caption_models"] = models
    # chain on the synthetic data
    mmeta = run_membership(root, reg, n_perm=n_perm, seed=seed, step="s39-battery")
    summary = run_classify(root, step="s39-battery")
    mot = run_motifs(root, S["codes"], fu, step="s39-battery")
    EA05.run("syn", reg, adir=root, inputs=(S["codes"][cap_idx], uids, cache, strata_cols),
             n_perm=lang_perm, battery_mode=True)
    # ---- verdicts ----
    mem = pd.read_parquet(os.path.join(root, "membership.parquet"))
    per = pd.read_parquet(os.path.join(root, "atom_layer_class.parquet"))
    unions = pd.read_parquet(os.path.join(root, "unions.parquet"))
    kinds, truth = S["kinds"], S["truth"]
    pos = mem[mem.member & (mem.log2_lift >= 0.5)]
    arms = {}
    # 1 planted regional / altitude atoms: member of the planted class AND top class by IndVal
    hit, top_ok = [], []
    for a in np.flatnonzero(np.isin(kinds, ["planted", "altitude"])):
        ln, cls = truth[a]
        h = ((pos.atom == a) & (pos.layer == ln) & (pos.class_label == cls)).any()
        r = per[(per.atom == a) & (per.layer == ln)]
        t = bool(len(r) and int(r.top_class_by_indval.iloc[0]) == cls)
        hit.append(bool(h)); top_ok.append(t)
    arms["regional_recovery"] = {"member_frac": float(np.mean(hit)), "top_indval_frac": float(np.mean(top_ok)),
                                 "n": len(hit), "pass": np.mean(hit) >= 0.9 and np.mean(top_ok) >= 0.9}
    # 1b lattice level: planted atoms' Gi* hot-spot cells lie inside the planted class (>= 50 % of the
    #    class's observed cells are hot; <= 2 % of the cells outside it are hot)
    cu_b = pd.read_parquet(os.path.join(root, "units", "cell_units.parquet"))
    cells_b = pd.read_parquet(os.path.join(root, "cells.parquet"))
    obs_b = cells_b.powered.to_numpy()
    zh = np.load(os.path.join(root, "fields", "hotspot_z.npy"))
    el_b = pd.read_parquet(os.path.join(root, "elements.parquet"))
    eidx_b = np.flatnonzero(el_b.powered.to_numpy() & ~el_b.dead.to_numpy())
    from scipy.stats import norm as _norm
    inside, outside = [], []
    for a in np.flatnonzero(kinds == "planted"):
        j = np.flatnonzero(eidx_b == a)
        if not len(j):
            continue
        z = zh[:, j[0]].astype(np.float64)
        q = bh_q(2 * _norm.sf(np.abs(z))); hot = (q <= HOTSPOT_Q) & (z > 0)
        ln, cls = truth[a]
        is_in = (cu_b[ln].to_numpy()[obs_b] == cls)
        inside.append(float(hot[is_in].mean())); outside.append(float(hot[~is_in].mean()))
    arms["lattice_hotspot_recovery"] = {"inside_hot_frac": float(np.mean(inside)) if inside else 0.0,
                                        "outside_hot_frac": float(np.mean(outside)) if outside else 1.0,
                                        "pass": bool(inside) and np.mean(inside) >= 0.5 and np.mean(outside) <= 0.02}
    # 2 global + hub atoms: flagged in <= 5 % of powered classes; hubs also A_g near uniform
    def flag_frac(kind):
        a = np.flatnonzero(kinds == kind)
        sub = mem[mem.atom.isin(a) & mem.class_powered]
        return float((sub.member & (sub.log2_lift.abs() >= 0.5)).mean()) if len(sub) else 0.0
    gf, hf = flag_frac("global"), flag_frac("hub")
    arms["global_hub_not_flagged"] = {"global_flag_frac": gf, "hub_flag_frac": hf, "pass": gf <= 0.05 and hf <= 0.05}
    # 3 capture confound: source atoms not members after residualization (<= 10 % of classes)
    cf = flag_frac("confound")
    arms["confound_controlled"] = {"confound_flag_frac": cf, "pass": cf <= 0.10}
    # 4 null FDR: members among null atoms <= 2 % of their powered pairs
    nf = flag_frac("null")
    arms["null_fdr"] = {"null_member_frac": nf, "pass": nf <= 0.02}
    # 5 union atoms: best union recovers the planted set (Jaccard >= 0.6) for >= 80 %
    jac = []
    for a in np.flatnonzero(kinds == "union"):
        planted = set(truth[a][1])
        r = unions[(unions.atom == a) & (unions.layer == "zone_k48")]
        found = set(int(x) for x in r.union_labels.iloc[0].split(",")) if len(r) else set()
        jac.append(len(planted & found) / max(len(planted | found), 1))
    arms["union_recovery"] = {"jaccard_mean": float(np.mean(jac)) if jac else 0.0,
                              "frac_ge_0.6": float(np.mean(np.array(jac) >= 0.6)) if jac else 0.0,
                              "pass": bool(jac) and np.mean(np.array(jac) >= 0.6) >= 0.8}
    # 6 motifs: each planted pair is a class-specific motif in its canton, and in <= 5 % of other classes
    motifs = pd.read_parquet(os.path.join(root, "motifs.parquet"))
    rec, spill = [], []
    n_cantons = int(S["frame_cls"]["canton"].max()) + 1
    for a in np.flatnonzero(kinds == "motif")[::2]:
        cls = truth[a][1]
        g = motifs[(((motifs.atom_i == a) & (motifs.atom_j == a + 1)) | ((motifs.atom_i == a + 1) & (motifs.atom_j == a)))]
        rec.append(bool(((g.layer == "canton") & (g.class_label == cls) & g.specific).any()))
        spill.append(float(((g.layer == "canton") & (g.class_label != cls) & g.specific).sum() / max(n_cantons - 1, 1)))
    arms["motif_recovery"] = {"recovered_frac": float(np.mean(rec)) if rec else 0.0,
                              "spill_frac": float(np.mean(spill)) if spill else 0.0,
                              "pass": bool(rec) and np.mean(rec) >= 2 / 3 and np.mean(spill) <= 0.05}
    # 7 terms: planted atoms term-associated with their planted term on top (>= 80 %)
    lang = pd.read_parquet(os.path.join(root, "language.parquet"))
    terms = pd.read_parquet(os.path.join(root, "terms.parquet"))
    acol = "atom" if "atom" in lang.columns else "element"
    top_hits, n_t = [], 0
    for a in np.flatnonzero(kinds == "planted"):
        key = a if acol == "atom" else f"syn:a{a}"
        la = lang[lang[acol] == key]
        if not len(la):
            continue
        n_t += 1
        ta = terms[terms[acol] == key]
        if len(ta):
            zc = [c for c in ta.columns if c.startswith("z_") or c in ("z", "consensus_z", "min_z")]
            zc = zc[-1] if zc else ta.columns[-1]
            top_hits.append(str(ta.sort_values(zc, ascending=False).iloc[0][[c for c in ta.columns if "term" in c][0]]) == f"term_e{a}")
        else:
            top_hits.append(False)
    arms["term_recovery"] = {"planted_top_term_frac": float(np.mean(top_hits)) if top_hits else 0.0, "n": n_t,
                             "pass": bool(top_hits) and np.mean(top_hits) >= 0.8}
    for v in arms.values():
        v["pass"] = bool(v["pass"])
    verdict = "PASS" if all(v["pass"] for v in arms.values()) else "FAIL"
    extra = {"arms": arms, "n_perm": n_perm, "seed": seed, "synthetic": {"N": N, "M": M},
             "seconds": time.time() - t0}
    with open(os.path.join(root, MARKER_NAME), "w") as f:
        json.dump({"verdict": verdict, "code_sha1": code_sha1(),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}, f, indent=1, default=float)
    with open(os.path.join(root, "battery_report.json"), "w") as f:
        json.dump({"verdict": verdict, **extra}, f, indent=1, default=float)
    log("s39-battery", f"{verdict} " + json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                       for kk, vv in v.items()} for k, v in arms.items()}, default=str) +
        f" ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["battery", "units", "fields", "membership", "classify", "motifs", "terms",
                                     "report", "all"])
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--n-perm-lang", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--codes", default=None, help="codes npz overriding the registered 7B dictionary (e.g. the pooled ViT-L region codes)")
    ap.add_argument("--out-dir", default=None, help="output directory overriding outputs_<variant>/regional_atoms")
    ap.add_argument("--element-prefix", default=None, help="element id prefix for --codes runs (e.g. vitl_region)")
    ap.add_argument("--terms-max-atoms", type=int, default=TERMS_MAX_ATOMS)
    ap.add_argument("--extra-caption-store", default=None,
                    help="opt-in: a targeted caption store (frames.parquet + caption_terms_cache.parquet + TARGETED_CAPTIONS_DONE.marker) unioned with the main campaign for the terms step")
    a = ap.parse_args()
    if a.step == "battery":
        return run_battery(n_perm=a.n_perm or 200, lang_perm=a.n_perm_lang or 60, keep=a.keep)
    reg = load_registration()
    out = a.out_dir or out_dir(a.variant); os.makedirs(out, exist_ok=True)
    regj = registration(reg)
    if a.codes:
        regj["codes_override"] = {"path": a.codes, "element_prefix": a.element_prefix,
                                  "note": "ViT-L region-SAE codes pooled to frame level (s39b); manifest/selector/units of the anchor variant"}
    with open(os.path.join(out, "registration.json"), "w") as f:
        json.dump(regj, f, indent=1, default=str)
    steps = {"units": lambda: step_units(a.variant, reg, out, a.force),
             "fields": lambda: step_fields(a.variant, reg, out, a.force, a.codes, a.element_prefix),
             "membership": lambda: step_membership(a.variant, reg, out, a.force, a.n_perm),
             "classify": lambda: step_classify(a.variant, reg, out, a.force),
             "motifs": lambda: step_motifs(a.variant, reg, out, a.force),
             "terms": lambda: step_terms(a.variant, reg, out, a.force, a.n_perm_lang, a.limit, a.terms_max_atoms, a.extra_caption_store),
             "report": lambda: step_report(a.variant, reg, out, a.force)}
    order = ["units", "fields", "membership", "classify", "motifs", "terms", "report"]
    todo = order if a.step == "all" else [a.step]
    for s in todo:
        rc = steps[s]()
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

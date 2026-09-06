#!/usr/bin/env python
"""s39c — UNTRUNCATED cell fields for the ViT-L region atoms, accumulated by streaming the corpus-wide
region-SAE shard codes (s36 production config) once. Replaces s39's `fields` step for the ViT-L arm of the
regional-feature test (design note S0): the frame-level top-64 pooling of s39b keeps only the strongest atoms
per frame and leaves 26,520 of 32,768 atoms without any frame (2026-09-06 13:23), although every atom is live
at the region level — so the per-cell statistics must be accumulated from the full per-frame maxima.

Per frame (selector rows only): code[a] = max over the frame's 64 region activations of atom a (no truncation).
Accumulated exactly as `ea_common.cell_fields` computes them: per 1-km cell the mean raw code and the firing
incidence per atom; the within-cell fixed-effects OLS on the registered capture design (closed form from the
accumulated cross-products XtY, XtX, per-cell design means); the capture-residualized cell mean; the within-cell
R² per atom. Also writes `elements.parquet` (support/power + the region-SAE atom badges), the untruncated
`caption_codes.npz` for channel A, and (if missing) `codes_selector.npz` from the s39b top-64 pooled codes for
the motif step. Outputs are byte-compatible with s39's `fields` step, so `s39_regional_atoms.py all` skips it.
`--test-against-cellfields` runs both paths on the same truncated input and asserts equality.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
from element_atlas.ea_common import capture_design, cell_fields, load_registration, log  # noqa: E402
from s39b_region_codes_pool import CONFIG, M, R, VITL_OUT  # noqa: E402

STEP = "s39c"
REPO = os.path.dirname(_HERE)


def frame_max(z):
    """Untruncated per-frame maxima from a shard's (n*64 x M) compact CSR: (frame, atom, vmax, count)."""
    indptr = z["indptr"]; ind = z["indices"].astype(np.int64); val = z["data"].astype(np.float32)
    n_rows = len(indptr) - 1
    row = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    key = (row // R) * M + ind
    order = np.argsort(key, kind="stable")
    key_s = key[order]; val_s = val[order]
    uniq, start = np.unique(key_s, return_index=True)
    vmax = np.maximum.reduceat(val_s, start)
    cnt = np.diff(np.append(start, len(key_s)))
    return uniq // M, uniq % M, vmax, cnt, n_rows // R


def truncate_topk(fr, at, vmax, cnt, K):
    o2 = np.lexsort((-vmax, fr))
    fr2, at2, vm2, ct2 = fr[o2], at[o2], vmax[o2], cnt[o2]
    first = np.r_[0, np.flatnonzero(np.diff(fr2)) + 1]
    rank = np.arange(len(fr2)) - np.repeat(first, np.diff(np.append(first, len(fr2))))
    keep = rank < K
    return fr2[keep], at2[keep], vm2[keep], ct2[keep]


class Accumulator:
    def __init__(self, n_cells, p, n_sel):
        self.S_raw = np.zeros((n_cells, M), np.float32)
        self.S_inc = np.zeros((n_cells, M), np.float32)
        self.sq = np.zeros(M, np.float64)
        self.XtY = np.zeros((p, M), np.float64)
        self.XtX = np.zeros((p, p), np.float64)
        self.xsum = np.zeros((n_cells, p), np.float64)
        self.n_c = np.zeros(n_cells, np.int64)
        self.n_fire = np.zeros(M, np.int64); self.act_sum = np.zeros(M, np.float64); self.act_max = np.zeros(M, np.float32)
        self.n_frames = 0; self.n_sel = n_sel

    def add(self, fr, at, vmax, cell_idx, X):
        """fr: local frame index (0..n-1) of the kept frames; cell_idx (n,), X (n x p) for those frames."""
        n = len(cell_idx)
        if n == 0:
            return
        S = sparse.csr_matrix((vmax, (fr, at)), shape=(n, M))
        Cc = sparse.csr_matrix((np.ones(n, np.float32), (cell_idx, np.arange(n))), shape=(self.S_raw.shape[0], n))
        P = (Cc @ S).tocoo()
        self.S_raw[P.row, P.col] += P.data.astype(np.float32)
        S1 = S.copy(); S1.data[:] = 1.0
        Pi = (Cc @ S1).tocoo()
        self.S_inc[Pi.row, Pi.col] += Pi.data.astype(np.float32)
        self.sq += np.bincount(at, weights=vmax.astype(np.float64) ** 2, minlength=M)
        Xd = X.astype(np.float64)
        self.XtY += np.asarray((S.T @ Xd).T)
        self.XtX += Xd.T @ Xd
        np.add.at(self.xsum, cell_idx, Xd)
        self.n_c += np.bincount(cell_idx, minlength=len(self.n_c))
        self.n_fire += np.bincount(at, minlength=M)
        self.act_sum += np.bincount(at, weights=vmax.astype(np.float64), minlength=M)
        np.maximum.at(self.act_max, at, vmax.astype(np.float32))
        self.n_frames += n

    def finish(self, ridge, fdir):
        n_c = np.maximum(self.n_c, 1)[:, None]
        mean_raw = np.lib.format.open_memmap(os.path.join(fdir, "field_mean_raw.npy"), mode="w+", dtype=np.float32, shape=self.S_raw.shape)
        mean_raw[:] = self.S_raw / n_c
        inc = np.lib.format.open_memmap(os.path.join(fdir, "field_incidence.npy"), mode="w+", dtype=np.float32, shape=self.S_inc.shape)
        inc[:] = self.S_inc / n_c
        xbar = self.xsum / n_c
        p = self.XtY.shape[0]
        XtY_w = self.XtY - (xbar * self.n_c[:, None]).T @ np.asarray(mean_raw, np.float64)
        XtX_w = self.XtX - (xbar * self.n_c[:, None]).T @ xbar
        beta = np.linalg.solve(XtX_w + ridge * np.eye(p), XtY_w) if p else np.zeros((0, M))
        xbar_g = (xbar * self.n_c[:, None]).sum(0) / max(self.n_frames, 1)
        mean_resid = np.lib.format.open_memmap(os.path.join(fdir, "field_mean_resid.npy"), mode="w+", dtype=np.float32, shape=self.S_raw.shape)
        for c0 in range(0, self.S_raw.shape[0], 4096):
            c1 = min(c0 + 4096, self.S_raw.shape[0])
            mean_resid[c0:c1] = mean_raw[c0:c1] - ((xbar[c0:c1] - xbar_g) @ beta)
        ss_w = self.sq - (self.n_c[:, None] * np.asarray(mean_raw, np.float64) ** 2).sum(0)
        ss_expl = (beta * XtY_w).sum(0) if p else np.zeros(M)
        r2 = np.where(ss_w > 0, ss_expl / np.maximum(ss_w, 1e-30), 0.0)
        for a in (mean_raw, inc, mean_resid):
            a.flush()
        return {"beta": beta.astype(np.float32), "r2_within": np.clip(r2, 0, 1).astype(np.float32), "n": self.n_c,
                "xbar_g": xbar_g.astype(np.float32)}


def elements_from_acc(acc, prefix, reg):
    N = acc.n_frames
    el = pd.DataFrame({"element": [f"{prefix}:a{i}" for i in range(M)], "atom": np.arange(M, dtype=np.int32),
                       "freq": (acc.n_fire / max(N, 1)).astype(np.float32), "n_firing": acc.n_fire,
                       "mean_act": (acc.act_sum / np.maximum(acc.n_fire, 1)).astype(np.float32), "max_act": acc.act_max,
                       "dead": acc.n_fire == 0})
    el["powered"] = el.n_firing >= int(reg["element_power"]["min_firing_frames"])
    el["sparse_element"] = ~el.powered
    el["nuisance_best_corr"] = np.float32(0.0); el["nuisance_best_cov"] = "n/a"; el["nuisance_suspect"] = False
    el["tier"] = "n/a"; el["tier_rank"] = np.int8(0); el["tier_basis"] = "s39c (no tiering)"
    el["seed_stability_unverified"] = True
    ap_ = os.path.join(VITL_OUT, "region_sae", CONFIG, "atoms.parquet")
    if os.path.exists(ap_):
        ra = pd.read_parquet(ap_).set_index("atom")
        for c in [c for c in ra.columns if c in ("seed_stable", "layout", "nuisance_suspect", "position_r2", "geo_gini_5km", "cls_atom", "cls_tier")]:
            el[c] = ra[c].reindex(el.atom.to_numpy()).to_numpy()
        if "seed_stable" in el.columns:
            el["seed_stability_unverified"] = False
    return el


def run(out, K_motifs=64, test_dir=None, max_shards=None):
    t0 = time.time()
    reg = load_registration()
    fdir = os.path.join(out, "fields"); os.makedirs(fdir, exist_ok=True)
    meta_p = os.path.join(fdir, "fields_meta.json")
    if os.path.exists(meta_p) and test_dir is None:
        log(STEP, f"SKIP (exists) {meta_p}"); return 0
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    from element_atlas import ea02_fields as EA02
    fu = pd.read_parquet(os.path.join(out, "units", "frame_units.parquet"), columns=["row", "cell"])
    rows = fu.row.to_numpy(); cid = fu.cell.to_numpy()
    cells = pd.read_parquet(os.path.join(out, "cells.parquet"), columns=["cell"]).cell.to_numpy()
    cell_idx = np.searchsorted(cells, cid)
    assert (cells[cell_idx] == cid).all()
    mask, _ = FP.train_selector("7b_v2")
    if not np.array_equal(np.flatnonzero(mask), rows):
        raise SystemExit("[s39c] selector rows differ from units — rerun units")
    fac = EA02.capture_factors("7b_v2", rows, reg)
    X, names = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"]))
    X = np.asarray(X, np.float32)
    log(STEP, f"design {X.shape[1]} columns; {len(rows):,} selector rows; {len(cells):,} cells ({time.time()-t0:.0f}s)")
    sae_dir = os.path.join(VITL_OUT, "region_sae", CONFIG)
    cdir = os.path.realpath(os.path.join(sae_dir, "codes"))
    stems = sorted(f[:-len(".codes.npz")] for f in os.listdir(cdir) if f.endswith(".codes.npz"))
    if max_shards:
        stems = stems[:max_shards]
    # caption frames (untruncated codes for channel A)
    frq = pd.read_parquet(os.path.join(REPO, "v2_data", "caption_campaign", "frames.parquet"), columns=["image_uid", "row"])
    cap_rows = frq.row.to_numpy(); cap_uid = frq.image_uid.to_numpy().astype(str)
    cpos = np.searchsorted(rows, cap_rows); cpos = np.clip(cpos, 0, len(rows) - 1)
    cap_in = rows[cpos] == cap_rows
    cap_rows, cap_uid = cap_rows[cap_in], cap_uid[cap_in]
    cap_order = np.argsort(cap_rows); cap_rows, cap_uid = cap_rows[cap_order], cap_uid[cap_order]
    cap_parts = []; seen_rows = []
    acc = Accumulator(len(cells), X.shape[1], len(rows))
    t1 = time.time()
    for i, st in enumerate(stems):
        z = np.load(os.path.join(cdir, st + ".codes.npz"))
        gi = np.load(os.path.join(cdir, st + ".global_index.npy"))
        if test_dir is not None:
            seen_rows.append(gi)
        fr, at, vmax, cnt, n = frame_max(z)
        if test_dir is not None:
            fr, at, vmax, cnt = truncate_topk(fr, at, vmax, cnt, K_motifs)
        pos = np.searchsorted(rows, gi); pos = np.clip(pos, 0, len(rows) - 1)
        keep = rows[pos] == gi                                  # selector membership per frame
        if not keep.any():
            continue
        kf = np.flatnonzero(keep)
        remap = np.full(n, -1, np.int64); remap[kf] = np.arange(len(kf))
        sel = remap[fr] >= 0
        acc.add(remap[fr[sel]], at[sel], vmax[sel], cell_idx[pos[kf]], X[pos[kf]])
        # caption frames in this shard
        cp = np.searchsorted(cap_rows, gi); cp = np.clip(cp, 0, max(len(cap_rows) - 1, 0))
        is_cap = (len(cap_rows) > 0) & (cap_rows[cp] == gi) if len(cap_rows) else np.zeros(n, bool)
        if is_cap.any():
            cf = np.flatnonzero(is_cap)
            rm2 = np.full(n, -1, np.int64); rm2[cf] = cp[cf]
            s2 = rm2[fr] >= 0
            cap_parts.append((rm2[fr[s2]], at[s2], vmax[s2]))
        if (i + 1) % 100 == 0:
            log(STEP, f"shards {i + 1}/{len(stems)}, frames {acc.n_frames:,} ({(time.time() - t1) / 60:.1f} min)")
    log(STEP, f"accumulated {acc.n_frames:,} selector frames from {len(stems)} shards; finishing fields")
    res = acc.finish(float(reg["capture_factors"].get("ridge", 1e-3)), fdir)
    np.save(os.path.join(fdir, "capture_beta.npy"), res["beta"])
    np.save(os.path.join(fdir, "r2_within.npy"), res["r2_within"])
    np.save(os.path.join(fdir, "cell_n.npy"), res["n"])
    if cap_parts:
        r_ = np.concatenate([p[0] for p in cap_parts]); c_ = np.concatenate([p[1] for p in cap_parts]); v_ = np.concatenate([p[2] for p in cap_parts])
        cc = sparse.csr_matrix((v_.astype(np.float32), (r_, c_)), shape=(len(cap_rows), M))
        sparse.save_npz(os.path.join(fdir, "caption_codes.npz"), cc)
        np.save(os.path.join(fdir, "caption_uids.npy"), cap_uid)
    el = elements_from_acc(acc, "vitl_region", reg)
    el.to_parquet(os.path.join(out, "elements.parquet"), index=False)
    sel_p = os.path.join(fdir, "codes_selector.npz")
    if not os.path.exists(sel_p):
        from s39_regional_atoms import load_codes_any
        full = load_codes_any(os.path.join(fdir, f"codes_frame_max{K_motifs}.npz"))
        sparse.save_npz(sel_p, full[rows].tocsr(), compressed=False); del full
    meta = {"n_cells": int(len(cells)), "n_elements": M, "design_columns": list(names), "shape": [int(len(cells)), M],
            "r2_within_median": float(np.median(res["r2_within"])), "fields": ["field_mean_raw", "field_incidence", "field_mean_resid"],
            "source": "s39c streaming accumulation of the UNTRUNCATED per-frame region maxima (config %s)" % CONFIG,
            "motif_codes": f"codes_selector.npz = s39b top-{K_motifs}-per-frame pooled codes (motifs only)",
            "n_frames": int(acc.n_frames), "n_caption_frames": int(len(cap_rows)), "seconds": time.time() - t0}
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1)
    log(STEP, f"fields: {len(cells):,} cells x {M:,} atoms; powered {int(el.powered.sum()):,}, dead {int(el.dead.sum()):,}; "
              f"within-cell R2 median {meta['r2_within_median']:.4f} ({(time.time() - t0) / 60:.1f} min)")
    if test_dir is not None:
        # identity against ea_common.cell_fields on the same truncated input
        from s39_regional_atoms import load_codes_any
        full = load_codes_any(os.path.join(test_dir, "fields", f"codes_frame_max{K_motifs}.npz"))
        seen = np.concatenate(seen_rows)
        pos = np.searchsorted(rows, seen); pos = np.clip(pos, 0, len(rows) - 1)
        present = np.zeros(len(rows), bool); present[pos[rows[pos] == seen]] = True   # selector frames the shards covered
        codes = full[rows[present]]
        ref = cell_fields(codes, cid[present], X[present].astype(np.float64), ridge=float(reg["capture_factors"].get("ridge", 1e-3)), step="s39c-test")
        ridx = np.searchsorted(cells, ref["cells"])
        for k, mine in (("mean_raw", np.load(os.path.join(fdir, "field_mean_raw.npy"), mmap_mode="r")),
                        ("inc", np.load(os.path.join(fdir, "field_incidence.npy"), mmap_mode="r")),
                        ("mean_resid", np.load(os.path.join(fdir, "field_mean_resid.npy"), mmap_mode="r"))):
            d = np.abs(np.asarray(mine[ridx]) - np.asarray(ref[k])).max()
            print(f"[s39c-test] {k}: max |diff| {d:.3e}", flush=True)
            assert d < 1e-3, k
        d = np.abs(res["beta"] - ref["beta"]).max(); print(f"[s39c-test] beta: max |diff| {d:.3e}"); assert d < 1e-2
        d = np.abs(res["r2_within"] - ref["r2_within"]).max(); print(f"[s39c-test] r2: max |diff| {d:.3e}"); assert d < 1e-3
        print("[s39c-test] IDENTICAL to ea_common.cell_fields", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(VITL_OUT, "regional_atoms"))
    ap.add_argument("--K-motifs", type=int, default=64)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--test-against-cellfields", default=None, help="s39b test dir with a pooled codes file; runs both paths on the same truncated input")
    a = ap.parse_args()
    return run(a.out, a.K_motifs, a.test_against_cellfields, a.max_shards)


if __name__ == "__main__":
    raise SystemExit(main())

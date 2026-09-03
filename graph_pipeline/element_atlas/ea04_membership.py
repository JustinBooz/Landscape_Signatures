#!/usr/bin/env python
"""ea04 — element -> unit membership: the ONE geographic BH family over
(powered elements) x (powered classes of every registered layer + every zone
rung), tested on the capture-residualized cell fields against the 2-D torus-
shift null (pooled standardised permutation, two-sided). Effect = log2 lift of
the raw cell mean (pseudo-count). Cluster composition is DESCRIPTIVE (shares
only; no test — the partition and the atoms share the embedding).
Outputs <atlas>/membership.parquet, composition.parquet, membership_meta.json.
REFUSES without a sha-pinned battery marker."""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from ea_common import (TorusNull, atlas_dir, bh_q, load_registration, log,
                       log2_lift, neff_blocks_per_class, require_battery)

STEP = "ea04"
EXCLUDED_COLUMNS = ("cluster", "bfs_nummer")   # descriptive / panel key, never a class layer


def class_maps(cu, reg, columns):
    """Compact per-layer class codes + power flags."""
    cp = reg["class_power"]
    out = []
    blk = cu.block.to_numpy()
    for col in columns:
        raw = cu[col].to_numpy()
        ok = raw >= 0
        if not ok.any():
            continue
        labels, codes = np.unique(raw[ok], return_inverse=True)
        c = np.full(len(raw), -1, np.int32); c[ok] = codes.astype(np.int32)
        n_cells = np.bincount(codes, minlength=len(labels))
        n_blk = neff_blocks_per_class(c, blk)
        pw = (n_cells >= int(cp["min_cells"])) & (n_blk >= int(cp["min_blocks_5km"]))
        out.append({"name": col, "codes": c, "n_cls": int(len(labels)),
                    "labels": labels.astype(np.int64), "n_cells": n_cells,
                    "n_blocks": n_blk, "powered": pw})
    return out


def run(variant, reg, force=False, synthetic_root=None, adir=None, n_perm=None,
        battery_mode=False):
    adir = adir or atlas_dir(variant)
    out_p = os.path.join(adir, "membership.parquet")
    if os.path.exists(out_p) and not force:
        log(STEP, f"SKIP (exists) {out_p}"); return 0
    if not battery_mode:                 # the battery certifies; it cannot require itself
        require_battery(STEP, synthetic_root)
    t0 = time.time()
    el = pd.read_parquet(os.path.join(adir, "elements.parquet"))
    cells = pd.read_parquet(os.path.join(adir, "cells.parquet"))
    cu = pd.read_parquet(os.path.join(adir, "units", "cell_units.parquet"))
    umeta = json.load(open(os.path.join(adir, "units", "units_meta.json")))
    Fr = np.load(os.path.join(adir, "fields", "field_mean_resid.npy"), mmap_mode="r")
    Fw = np.load(os.path.join(adir, "fields", "field_mean_raw.npy"), mmap_mode="r")
    Fi = np.load(os.path.join(adir, "fields", "field_incidence.npy"), mmap_mode="r")
    obs = cells.powered.to_numpy()                       # observed-support cells only
    ep = el.powered.to_numpy() & ~el.dead.to_numpy()
    eidx = np.flatnonzero(ep)
    F = np.ascontiguousarray(Fr[obs][:, eidx], dtype=np.float32)
    Fraw = np.ascontiguousarray(Fw[obs][:, eidx], dtype=np.float32)
    Finc = np.ascontiguousarray(Fi[obs][:, eidx], dtype=np.float32)
    layer_cols = [c for c in umeta["class_columns"] if c not in EXCLUDED_COLUMNS]
    cms = class_maps(cu[obs].reset_index(drop=True), reg, layer_cols)
    log(STEP, f"{len(eidx):,} powered elements × {sum(m['n_cls'] for m in cms)} classes in "
              f"{len(cms)} layers on {int(obs.sum()):,} observed cells")
    nl = reg["torus_null"]
    tn = TorusNull(cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs],
                   [(m["name"], m["codes"], m["n_cls"]) for m in cms],
                   n_perm=int(n_perm or nl["n_perm"]), seed=int(nl["seed"]),
                   min_shift_m=float(nl["min_shift_m"]), cell_m=float(reg["lattice"]["cell_m"]),
                   min_kept_frac=float(nl.get("min_kept_frac", 0.5)),
                   min_draws=int(nl.get("min_draws", 100)))
    pw_cls = np.concatenate([m["powered"] for m in cms])
    powered = np.broadcast_to(pw_cls[:, None], (tn.C, len(eidx)))
    res = tn.run(F, powered, step=STEP)
    O0 = tn.onehot()
    n_per = np.asarray(O0.sum(1)).ravel()
    mean_raw_c = (O0 @ Fraw) / np.maximum(n_per, 1)[:, None]
    inc_c = (O0 @ Finc) / np.maximum(n_per, 1)[:, None]
    g_raw = Fraw.mean(0); g_inc = Finc.mean(0)
    lift = log2_lift(mean_raw_c, g_raw[None, :])
    q = bh_q(res["p"].ravel()).reshape(res["p"].shape)
    fam = reg["families"]["geographic"]
    sig = np.isfinite(q) & (q <= float(fam["q"])) & \
        (np.abs(lift) >= float(fam["effect_floor_log2_lift"]))
    rows = []
    for li, m in enumerate(cms):
        o0 = tn.offsets[li]
        for ci in range(m["n_cls"]):
            r = o0 + ci
            rows.append(pd.DataFrame({
                "element": el.element.to_numpy()[eidx], "atom": el.atom.to_numpy()[eidx],
                "layer": m["name"], "class_label": int(m["labels"][ci]),
                "n_cells": int(m["n_cells"][ci]), "n_blocks": int(m["n_blocks"][ci]),
                "class_powered": bool(m["powered"][ci]),
                "d_obs": res["d_obs"][r].astype(np.float32),
                "z": res["z"][r].astype(np.float32), "p": res["p"][r],
                "p_emp": res["p_emp"][r], "z_null_max": res["z_null_max"][r], "n_draws": res["n_draws"][r], "q": q[r],
                "log2_lift": lift[r].astype(np.float32),
                "mean_raw_in": mean_raw_c[r].astype(np.float32),
                "incidence_in": inc_c[r].astype(np.float32),
                "incidence_lift": np.log2((inc_c[r] + 1e-4) / (g_inc + 1e-4)).astype(np.float32),
                "member": sig[r]}))
    mem = pd.concat(rows, ignore_index=True)
    mem.to_parquet(out_p, index=False)
    cm_p = os.path.join(adir, "fields", "composition_mass.npy")
    if os.path.exists(cm_p):
        mass = np.load(cm_p); cnt = np.load(os.path.join(adir, "fields", "composition_count.npy"))
        n_cl = np.load(os.path.join(adir, "fields", "composition_cluster_n.npy"))
        share = mass / np.maximum(mass.sum(0, keepdims=True), 1e-30)
        base = n_cl / n_cl.sum()
        K = mass.shape[0]
        comp = pd.DataFrame({
            "element": np.repeat(el.element.to_numpy(), K), "atom": np.repeat(el.atom.to_numpy(), K),
            "cluster": np.tile(np.arange(K), len(el)),
            "mass_share": share.T.ravel().astype(np.float32),
            "share_over_base": (share / base[:, None]).T.ravel().astype(np.float32),
            "n_firing_in_cluster": cnt.T.ravel().astype(np.int64),
            "cluster_n": np.tile(n_cl, len(el))})
        comp = comp[comp.n_firing_in_cluster > 0]
        comp.to_parquet(os.path.join(adir, "composition.parquet"), index=False)
    meta = {"variant": variant, "n_elements_tested": int(len(eidx)),
            "n_pairs_in_family": int(np.isfinite(res["p"]).sum()),
            "n_members": int(sig.sum()), "n_elements_with_member": int(sig.any(0).sum()),
            "null": {"n_perm": tn.n_perm, "n_pool": res["n_pool"], "p_floor": res["floor"],
                     "min_shift_cells": tn.min_shift_cells, "grid": [tn.W, tn.H]},
            "layers": [{"name": m["name"], "n_classes": m["n_cls"],
                        "n_powered": int(m["powered"].sum())} for m in cms],
            "family": fam, "seconds": time.time() - t0}
    with open(os.path.join(adir, "membership_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(STEP, f"family {meta['n_pairs_in_family']:,} pairs; members {meta['n_members']:,} "
              f"over {meta['n_elements_with_member']:,} elements; p-floor {res['floor']:.2e} "
              f"({meta['seconds']:.0f}s) -> {out_p}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-perm", type=int, default=None)
    a = ap.parse_args()
    reg = load_registration()
    return run(a.variant or reg["anchor_variant"], reg, a.force, n_perm=a.n_perm)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Element Atlas known-answer battery. Planted synthetic corpus run through the
REAL step code (cell_fields, ea04.run, ea05.run, ea06.run) under
outputs_synthetic/element_atlas_battery/. Arms (all must PASS for the marker):
  1 FDR calibration — null elements (spatially autocorrelated firing) produce
    <= 2 % member pairs and <= 10 % elements with any member; null-pair p is
    roughly uniform (frac p<0.05 within [0.02, 0.10]).
  2 power — >= 90 % of planted elements recover their planted class.
  3 confound removal — capture-source-driven elements (source confounded with
    region) are members on the RAW field but not on the residualized field
    (resid members <= 20 % of confound elements; raw members >= 50 %).
  4 term recovery — >= 90 % of planted elements are term-associated with the
    planted term as top term (>= 80 %); null+confound term-associated <= 10 %.
Writes ELEMENT_ATLAS_BATTERY_CERTIFIED.marker (sha-pinned) — ea04/05/06 refuse
to run on real data without it. CPU-light (~1-2 min)."""
from __future__ import annotations
import argparse
import copy
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter

import ea04_membership as EA04
import ea05_language as EA05
import ea06_synthesis as EA06
from ea_common import (_GP, BATTERY_MARKER_NAME, TorusNull, block_key, capture_design,
                       cell_coords, cell_fields, cell_key, load_registration, log,
                       majority_per_cell, write_marker)

STEP = "ea_battery"
ROOT = os.path.join(_GP, "outputs_synthetic", "element_atlas_battery")


def voronoi_classes(W, H, k, rng):
    seeds = np.c_[rng.uniform(0, W, k), rng.uniform(0, H, k)]
    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    d = (gx[..., None] - seeds[:, 0]) ** 2 + (gy[..., None] - seeds[:, 1]) ** 2
    return d.argmin(-1).astype(np.int32)                  # W x H


def generate(rng, W=350, H=220, mean_frames=3, n_planted=20, n_weak=10, n_conf=10, n_null=50):
    gx_c, gy_c = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    n_per = np.maximum(rng.poisson(mean_frames, (W, H)), 1)
    gx = np.repeat(gx_c.ravel(), n_per.ravel()); gy = np.repeat(gy_c.ravel(), n_per.ravel())
    N = len(gx)
    xy = np.c_[(gx + rng.uniform(0, 1, N)) * 1000.0, (gy + rng.uniform(0, 1, N)) * 1000.0]
    # realistic class geometry: CH is ~350 x 220 km of 1-km cells; cantons ~26,
    # STL types ~38, joint zones 15-53 labels — a handful of huge blobs would
    # leave the torus null too few independent shifts (battery v0 lesson)
    layers = {"regionA": voronoi_classes(W, H, 12, rng), "zone_k10": voronoi_classes(W, H, 15, rng),
              "zone_k39": voronoi_classes(W, H, 44, rng)}
    frame_cls = {k: v[gx, gy] for k, v in layers.items()}
    # capture source confounded with regionA
    src_p = rng.dirichlet(np.ones(3) * 0.7, size=12)   # source mix differs by region
    cum = np.cumsum(src_p, 1)
    src = (rng.uniform(size=N)[:, None] > cum[frame_cls["regionA"]]).sum(1).astype(np.int64)
    month = rng.integers(1, 13, N)
    M = n_planted + n_weak + n_conf + n_null
    rate = np.full((N, M), 0.05, np.float32)
    truth = []
    lnames = list(layers)
    for e in range(n_planted + n_weak):
        ln = lnames[e % 3]; cls = (e // 3) % (layers[ln].max() + 1)
        rate[frame_cls[ln] == cls, e] += 0.35 if e < n_planted else 0.08   # weak = measured, not gated
        truth.append((ln, cls))
    for e in range(n_planted + n_weak, n_planted + n_weak + n_conf):
        rate[src == 1, e] += 0.40                        # source only
        truth.append(("source", 1))
    for e in range(n_planted + n_weak + n_conf, M):
        f = gaussian_filter(rng.normal(size=(W, H)), 5.0)
        f = f / f.std()
        rate[:, e] = 0.08 * np.clip(1 + 0.6 * f[gx, gy], 0.1, None)
        truth.append(("null", -1))
    fire = rng.uniform(size=(N, M)) < rate
    mag = rng.lognormal(0.0, 0.4, size=(N, M)).astype(np.float32)
    codes = sparse.csr_matrix(np.where(fire, mag, 0).astype(np.float32))
    return dict(N=N, M=M, xy=xy, gx=gx, gy=gy, frame_cls=frame_cls, src=src, month=month,
                codes=codes, truth=truth, n_planted=n_planted, n_weak=n_weak, n_conf=n_conf,
                n_null=n_null)


def captions(rng, S, cap_idx, models, n_bg=40):
    """Synthetic caption term sets: background terms + a planted term per
    planted element that co-occurs with its firing (p 0.5 vs 0.03 base), with a
    model-specific recall loss so the four models disagree realistically."""
    npl = S["n_planted"]
    fire = (S["codes"][cap_idx][:, :npl] > 0).toarray()            # n x npl
    n = len(cap_idx)
    bg_p = rng.uniform(0.02, 0.3, n_bg)
    rows = []
    for m_i, m in enumerate(models):
        drop = 0.15 * m_i
        bg = rng.uniform(size=(n, n_bg)) < bg_p[None, :]
        pt = rng.uniform(size=(n, npl)) < np.where(fire, 0.5, 0.03) * (1 - drop)
        for j, gi in enumerate(cap_idx):
            t = [f"bg{k}" for k in np.flatnonzero(bg[j])] + [f"term_e{e}" for e in np.flatnonzero(pt[j])]
            rows.append({"image_uid": f"u{gi}", "model": m, "lang": "en", "terms": t})
    return pd.DataFrame(rows)


def run(n_perm=200, lang_perm=100, seed=20260902, keep=False):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    reg = copy.deepcopy(load_registration())
    reg["signature_frame"]["zone_rungs"] = [10, 39]
    reg["torus_null"]["n_perm"] = n_perm
    reg["families"]["language"]["n_perm"] = lang_perm
    if os.path.exists(ROOT) and not keep:
        shutil.rmtree(ROOT)
    adir = ROOT; os.makedirs(os.path.join(adir, "fields"), exist_ok=True)
    os.makedirs(os.path.join(adir, "units"), exist_ok=True)
    S = generate(rng)
    M, N = S["M"], S["N"]
    log(STEP, f"synthetic corpus N={N:,} frames, M={M} elements (planted {S['n_planted']}, "
              f"weak {S['n_weak']}, confound {S['n_conf']}, null {S['n_null']})")
    # elements.parquet (synthetic score stage)
    freq = np.asarray((S["codes"] > 0).mean(0)).ravel()
    el = pd.DataFrame({"element": [f"syn:a{i}" for i in range(M)], "atom": np.arange(M, dtype=np.int32),
                       "freq": freq.astype(np.float32), "n_firing": (freq * N).astype(np.int64),
                       "mean_act": np.float32(1.0), "max_act": np.float32(3.0), "dead": False,
                       "nuisance_best_corr": np.float32(0.0), "nuisance_best_cov": "none",
                       "nuisance_suspect": False, "powered": True, "sparse_element": False,
                       "tier": "T2", "tier_rank": np.int8(1), "tier_basis": "battery",
                       "seed_stability_unverified": True})
    el.to_parquet(os.path.join(adir, "elements.parquet"), index=False)
    # units (real helpers)
    cell_m = float(reg["lattice"]["cell_m"])
    gx, gy = cell_coords(S["xy"], cell_m); cid = cell_key(gx, gy)
    cs, n_c = np.unique(cid, return_counts=True)
    cgx, cgy = (cs >> 20), (cs & ((1 << 20) - 1))
    cells = pd.DataFrame({"cell": cs, "gx": cgx.astype(np.int32), "gy": cgy.astype(np.int32),
                          "e": cgx * cell_m + cell_m / 2, "n": cgy * cell_m + cell_m / 2,
                          "n_frames": n_c.astype(np.int32),
                          "powered": n_c >= int(reg["lattice"]["min_frames_per_cell"])})
    cells.to_parquet(os.path.join(adir, "cells.parquet"), index=False)
    cu = pd.DataFrame({"cell": cs})
    class_cols = list(S["frame_cls"])
    for c in class_cols:
        cu[c] = majority_per_cell(cid, S["frame_cls"][c].astype(np.int64), cs)
    cu["cluster"] = -1
    cu["block"] = block_key(cells[["e", "n"]].to_numpy(), float(reg["lattice"]["block_m"]))
    cu.to_parquet(os.path.join(adir, "units", "cell_units.parquet"), index=False)
    with open(os.path.join(adir, "units", "units_meta.json"), "w") as f:
        json.dump({"class_columns": class_cols + ["cluster"]}, f)
    # fields (real ea02 core)
    X, names = capture_design({"source": np.array(["s%d" % s for s in S["src"]]),
                               "capture_month": S["month"].astype(str)}, max_levels=12)
    res = cell_fields(S["codes"], cid, X, out=os.path.join(adir, "fields"), step=STEP)
    assert np.array_equal(res["cells"], cs)
    with open(os.path.join(adir, "fields", "fields_meta.json"), "w") as f:
        json.dump({"shape": [int(len(cs)), M], "design_columns": names,
                   "r2_within_median": float(np.nanmedian(res["r2_within"]))}, f)
    # membership (real ea04)
    EA04.run("synthetic", reg, force=True, adir=adir, battery_mode=True)
    mem = pd.read_parquet(os.path.join(adir, "membership.parquet"))
    # raw-field comparison for the confound arm (same null, raw field)
    obs = cells.powered.to_numpy()
    cms = EA04.class_maps(cu[obs].reset_index(drop=True), reg, class_cols)
    tn = TorusNull(cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs],
                   [(m["name"], m["codes"], m["n_cls"]) for m in cms], n_perm=n_perm,
                   seed=int(reg["torus_null"]["seed"]), min_shift_m=float(reg["torus_null"]["min_shift_m"]),
                   min_kept_frac=float(reg["torus_null"].get("min_kept_frac", 0.5)),
                   min_draws=int(reg["torus_null"].get("min_draws", 100)))
    Fraw = np.load(os.path.join(adir, "fields", "field_mean_raw.npy"))[obs]
    pw = np.broadcast_to(np.concatenate([m["powered"] for m in cms])[:, None], (tn.C, M))
    rr = tn.run(Fraw, pw, step=STEP + ":raw")
    from ea_common import bh_q, log2_lift
    O0 = tn.onehot(); n_per = np.asarray(O0.sum(1)).ravel()
    lift_raw = log2_lift((O0 @ Fraw) / np.maximum(n_per, 1)[:, None], Fraw.mean(0)[None, :])
    q_raw = bh_q(rr["p"].ravel()).reshape(rr["p"].shape)
    sig_raw = np.isfinite(q_raw) & (q_raw <= 0.01) & (np.abs(lift_raw) >= 0.5)
    # language (real ea05) on a caption sample
    models = reg["language"]["caption_models"]
    cap_idx = np.sort(rng.choice(N, 8000, replace=False))
    cache = captions(rng, S, cap_idx, models)
    uids = np.array([f"u{i}" for i in cap_idx])
    strata = [S["frame_cls"]["zone_k39"][cap_idx].astype(str), S["src"][cap_idx].astype(str)]
    EA05.run("synthetic", reg, force=True, adir=adir, battery_mode=True,
             inputs=(S["codes"][cap_idx], uids, cache, strata))
    lang = pd.read_parquet(os.path.join(adir, "language.parquet"))
    EA06.run("synthetic", reg, force=True, adir=adir, battery_mode=True, n_sheets=5, no_rasters=True)
    # ---- verdicts ----
    np_, nw_, nc_ = S["n_planted"], S["n_weak"], S["n_conf"]
    kind = np.array(["planted"] * np_ + ["weak"] * nw_ + ["confound"] * nc_ + ["null"] * S["n_null"])
    mem["kind"] = kind[mem.atom.to_numpy()]
    tested = mem[np.isfinite(mem.p)]
    nul = tested[tested.kind == "null"]
    a1 = {"null_member_pair_frac": float(nul.member.mean()),
          "null_elements_with_member_frac": float(nul.groupby("atom").member.any().mean()),
          "null_p_lt_05_frac": float((nul.p < 0.05).mean()),
          "null_p_lt_01_frac": float((nul.p < 0.01).mean())}
    a1["pass"] = (a1["null_member_pair_frac"] <= 0.02 and a1["null_elements_with_member_frac"] <= 0.10
                  and 0.02 <= a1["null_p_lt_05_frac"] <= 0.10)
    hit = []
    for e in range(np_):
        ln, cls = S["truth"][e]
        r = tested[(tested.atom == e) & (tested.layer == ln) & (tested.class_label == cls)]
        hit.append(bool(len(r) and r.member.iloc[0]))
    weak_hit = []
    for e in range(np_, np_ + nw_):
        ln, cls = S["truth"][e]
        r = tested[(tested.atom == e) & (tested.layer == ln) & (tested.class_label == cls)]
        weak_hit.append(bool(len(r) and r.member.iloc[0]))
    a2 = {"planted_recovered_frac": float(np.mean(hit)),
          "weak_recovered_frac_measured": float(np.mean(weak_hit)),
          "pass": float(np.mean(hit)) >= 0.9}
    conf_atoms = np.arange(np_ + nw_, np_ + nw_ + nc_)
    resid_conf = tested[tested.kind == "confound"].groupby("atom").member.any()
    raw_conf = sig_raw[:, conf_atoms].any(0)
    a3 = {"confound_resid_member_frac": float(resid_conf.mean()),
          "confound_raw_member_frac": float(raw_conf.mean()),
          "planted_raw_member_frac": float(sig_raw[:, :np_].any(0).mean())}
    a3["pass"] = a3["confound_resid_member_frac"] <= 0.2 and a3["confound_raw_member_frac"] >= 0.5
    lt = lang[lang.atom.isin(range(M)) & lang.p.notna()].copy()
    lt["kind"] = kind[lt.atom.to_numpy()]
    pl = lt[lt.kind == "planted"]
    top_ok = [(f"term_e{a}" == t) for a, t in zip(pl.atom, pl.top_term)]
    oth = lt[~lt.kind.isin(["planted", "weak"])]
    a4 = {"planted_term_associated_frac": float(pl.nameable.mean()) if len(pl) else 0.0,
          "planted_top_term_correct_frac": float(np.mean(top_ok)) if top_ok else 0.0,
          "other_term_associated_frac": float(oth.nameable.mean()) if len(oth) else 0.0,
          "n_planted_tested": int(len(pl)), "n_other_tested": int(len(oth))}
    a4["pass"] = (a4["planted_term_associated_frac"] >= 0.9 and a4["planted_top_term_correct_frac"] >= 0.8
                  and a4["other_term_associated_frac"] <= 0.1)
    arms = {"arm1_fdr": a1, "arm2_power": a2, "arm3_confound": a3, "arm4_terms": a4}
    verdict = "PASS" if all(v["pass"] for v in arms.values()) else "FAIL"
    extra = {"arms": arms, "n_perm": n_perm, "lang_perm": lang_perm, "seed": seed,
             "N": int(N), "M": int(M), "seconds": time.time() - t0}
    write_marker(os.path.join(ROOT, BATTERY_MARKER_NAME), verdict, extra)
    with open(os.path.join(ROOT, "battery_report.json"), "w") as f:
        json.dump({"verdict": verdict, **extra}, f, indent=1)
    log(STEP, f"{verdict} {json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in arms.items()})} "
              f"({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--lang-perm", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260902)
    a = ap.parse_args()
    return run(a.n_perm, a.lang_perm, a.seed)


if __name__ == "__main__":
    raise SystemExit(main())

"""
Archetype representative-sample assembler (vlm_characterization_spec.md, 2026-06-08).
=====================================================================================
Produce the de-duplicated, band+isolation-controlled representative samples the
VLM characterization captions — for axis poles and persistent communities now;
modes when gap-verdict-refresh has emitted mode_roots_pooled_top50.

Principled size (spec): target N=100 / archetype (±10% 95%-CI on concept
frequency; good contrastive power), cap=150 as saturation headroom (saturation
itself measured at caption time over the ordered sample). Distinctness:
- de-dup by LOCATION (≈DEDUP_M grid) so N counts distinct scenes, not near-dup
  frames;
- axis poles drawn from the extreme BAND (top/bottom BAND_FRAC on the target
  axis) with the other 15 axes held near median (ISOLATION) so the set is
  representative of the pole AND attributable to that one axis.

Output: outputs/archetype_samples.parquet
  [archetype_id, kind, backbone, role, global_index, frame, rank, score,
   is_isolated, is_primary, dedup_cell, lv95_E, lv95_N]
CPU-only, thread-capped by the caller.
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

OUT7 = os.path.join(BASE, "outputs")
AXIS_SCORES = os.path.join(OUT7, "axis_atlas", "axis_scores.parquet")
ATLAS = os.path.join(OUT7, "persistence_atlas", "atlas.parquet")
SUMMARY = os.path.join(OUT7, "cluster_signatures_summary.parquet")
LEIDEN = os.path.join(OUT7, "leiden_native4096_k100_snn_jaccard_res100_seed0.npy")
MANIFEST = os.path.join(OUT7, "manifest.parquet")
REPORTS = {"7b": (OUT7, "native4096"),
           "vith16plus": (os.path.join(BASE, "outputs_vith16plus"), "native1280"),
           "vjepa2": (os.path.join(BASE, "outputs_vjepa2"), "native1664")}

BAND_FRAC = 0.02     # extreme tail band per pole
ISO_Z = 2.0          # other axes within this |z| = "near median" (isolated)
DEDUP_M = 20.0       # location grid for de-duplication (metres, LV95)
SEED = 0


def log(m):
    print(f"[samples] {m}", flush=True)


def _coords():
    m = pd.read_parquet(MANIFEST, columns=["lv95_easting", "lv95_northing"])
    return (m.lv95_easting.to_numpy(np.float64),
            m.lv95_northing.to_numpy(np.float64))


def _dedup_cells(E, N, gid):
    return (np.floor(E[gid] / DEDUP_M).astype(np.int64) * 4_000_000
            + np.floor(N[gid] / DEDUP_M).astype(np.int64))


def axis_samples(n, cap, E, N):
    df = pd.read_parquet(AXIS_SCORES)
    gi = df["global_index_7b"].to_numpy(np.int64)
    axcols = [c for c in df.columns if c.startswith("axis_")]
    Z = df[axcols].to_numpy(np.float32)
    rows = []
    for ai, col in enumerate(axcols):
        s = Z[:, ai]
        other_max = np.abs(np.delete(Z, ai, axis=1)).max(axis=1)
        for sign, role in ((+1, "+"), (-1, "-")):
            v = s * sign
            thr = np.quantile(v, 1.0 - BAND_FRAC)
            band = np.flatnonzero(v >= thr)
            # de-dup by location: keep the most-extreme row per cell
            cells = _dedup_cells(E, N, gi[band])
            order = np.argsort(-v[band])
            seen = set()
            keep = []
            for idx in order:
                c = int(cells[idx])
                if c in seen:
                    continue
                seen.add(c); keep.append(idx)
                if len(keep) >= cap * 3:           # enough to apply isolation
                    break
            keep = np.array(keep)
            # ISOLATION = DOMINANCE: the target axis is this point's most-extreme
            # axis (|z_a| > max|other 15|). Scale-free + multiplicity-aware,
            # unlike a fixed |z| cutoff (max of 15 std-normals ~2.1, so a fixed
            # 2.0 rejects isolation by chance). Margin >0 = how clearly a leads.
            margin = v[band[keep]] - other_max[band[keep]]
            iso = margin > 0
            # prefer dominant, then by lead margin (clean attribution first)
            ordsel = np.lexsort((-margin, ~iso))
            sel = keep[ordsel][:cap]
            for rank, k in enumerate(sel):
                g = int(gi[band[k]])
                rows.append({"archetype_id": f"axis{ai+1:02d}{role}",
                             "kind": "axis_pole", "backbone": "7b",
                             "role": f"pole{role}", "global_index": g,
                             "frame": "7b", "rank": rank,
                             "score": float(v[band[k]]),
                             "dominance_margin": float(
                                 v[band[k]] - other_max[band[k]]),
                             "is_isolated": bool(
                                 v[band[k]] > other_max[band[k]]),
                             "is_primary": rank < n,
                             "dedup_cell": int(_dedup_cells(E, N,
                                                            np.array([g]))[0]),
                             "lv95_E": float(E[g]), "lv95_N": float(N[g])})
        log(f"axis {ai+1}: +/- poles sampled (cap {cap})")
    return rows


def community_samples(n, cap, E, N):
    if not (os.path.exists(ATLAS) and os.path.exists(LEIDEN)):
        log("communities: atlas/leiden missing — skip"); return []
    atlas = pd.read_parquet(ATLAS)
    keep_ids = list(atlas.index[atlas.tier != "-"]) if "tier" in atlas else []
    lab = np.load(LEIDEN)
    med = {}
    if os.path.exists(SUMMARY):
        s = pd.read_parquet(SUMMARY).set_index("cluster_id")
        if "medoid_global_index" in s:
            med = s["medoid_global_index"].dropna().astype(int).to_dict()
    rng = np.random.default_rng(SEED)
    rows = []
    for cid in keep_ids:
        members = np.flatnonzero(lab == cid)
        if members.size == 0:
            continue
        cells = _dedup_cells(E, N, members)
        # one representative per cell (first occurrence), then sample
        _, uniq = np.unique(cells, return_index=True)
        pool = members[np.sort(uniq)]
        take = pool if pool.size <= cap else rng.choice(pool, cap, replace=False)
        take = list(take)
        m = med.get(int(cid))
        if m is not None and m not in take:
            take = [m] + take[:cap - 1]
        for rank, g in enumerate(take):
            g = int(g)
            rows.append({"archetype_id": f"comm_c{int(cid)}",
                         "kind": "community", "backbone": "7b",
                         "role": "medoid" if g == m else "member",
                         "global_index": g, "frame": "7b", "rank": rank,
                         "is_isolated": True, "is_primary": rank < n,
                         "score": float("nan"),
                         "dedup_cell": int(_dedup_cells(E, N,
                                                        np.array([g]))[0]),
                         "lv95_E": float(E[g]), "lv95_N": float(N[g])})
    log(f"communities: {len(keep_ids)} persistent, sampled (cap {cap})")
    return rows


def mode_samples(n, cap):
    """Per backbone, the pooled mode roots (each a density peak). Neighborhood
    expansion to N around each root needs the per-backbone kNN — deferred to a
    later addition; for now emit the roots themselves so they enter the pipeline
    as soon as gap-verdict-refresh writes them."""
    rows = []
    for fr, (od, tag) in REPORTS.items():
        p = os.path.join(od, "clusterability_report_manifoldnull.json")
        if not os.path.exists(p):
            continue
        g = (json.load(open(p)) or {}).get("gap_statistic") or {}
        roots = g.get("mode_roots_pooled_top50") or []
        for rank, r in enumerate(roots):
            rows.append({"archetype_id": f"mode_{fr}_{rank:02d}",
                         "kind": "mode", "backbone": fr, "role": "core",
                         "global_index": int(r["global_index"]), "frame": fr,
                         "rank": rank, "is_isolated": True,
                         "is_primary": True, "score": float(
                             r.get("max_persistence", float("nan"))),
                         "dedup_cell": -1, "lv95_E": float("nan"),
                         "lv95_N": float("nan")})
    if rows:
        log(f"modes: {len(rows)} roots across backbones (neighborhood expansion "
            f"TODO post-verdict-refresh)")
    else:
        log("modes: no manifoldnull reports yet (gap-verdict-refresh pending) — skip")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="primary sample size")
    ap.add_argument("--cap", type=int, default=150, help="saturation headroom cap")
    a = ap.parse_args()
    E, N = _coords()
    rows = (axis_samples(a.n, a.cap, E, N)
            + community_samples(a.n, a.cap, E, N)
            + mode_samples(a.n, a.cap))
    df = pd.DataFrame(rows)
    out = os.path.join(OUT7, "archetype_samples.parquet")
    df.to_parquet(out, index=False)
    log(f"wrote {out}: {len(df):,} rows, {df.archetype_id.nunique()} archetypes")
    summ = (df.groupby(["kind", "archetype_id"]).size()
            .groupby("kind").agg(["count", "mean", "min", "max"]))
    log(f"per-kind archetypes × sample size:\n{summ}")
    iso = df[df.kind == "axis_pole"].groupby("archetype_id").is_isolated.mean()
    log(f"axis-pole isolation fraction: median {iso.median():.2f} "
        f"(min {iso.min():.2f})")


if __name__ == "__main__":
    main()

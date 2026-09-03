"""
Archetype representative-sample assembler (vlm_characterization_spec.md;
EXPANDED 2026-07-02 for the VLM refresh).
=====================================================================================
Produce the de-duplicated, band+isolation-controlled representative samples the
VLM characterization captions. Five kinds:
  axis_pole     32 MCCA shared axes x 2 poles (axis_atlas/axis_scores.parquet)
  ica_pole      32 FastICA 7B axes x 2 poles (axes_extra/, sign-oriented by
                axes_extra/ica_orientation.json — written by qc annotate)
  community     ALL reference-Leiden communities (--all-communities) or the
                persistence-atlas tier
  aa_archetype  48 archetypal-analysis pure types (archetypes/
                archetype_mixture_full.npy): top mixture weight + dominance
  mode          density-mode roots + kNN-neighborhood expansion (vith roots
                TRANSLATED to the 7b frame via cross_variant_alignment.parquet
                so the gid keyspace stays single-frame)

Principled sizes (spec + 2026-07-02 "bigger poles" decision): per-kind
n (primary) / cap (saturation headroom); see the flag defaults.
Distinctness: location de-dup (DEDUP_M grid); poles/AA additionally
dominance-isolated (the target axis/archetype is the point's most-extreme one).

QC prefilter (qc_archetype_images.py): constructed-extreme kinds (axis_pole /
ica_pole / aa_archetype) drop candidates with p_artifact >= tau BEFORE
selection, with per-part excluded counts logged (never silent). Communities and
modes are NEVER filtered — flagged only, downstream.

--finalize (run AFTER extraction + qc metrics): sets three columns in place —
  caption_set   jpg exists, QC-pass (pole kinds), top-n by rank  -> Stage A/Σ
  stage_b_set   top-STAGEB_TOPK of caption_set per part          -> Stage B
  qc_flag       the per-row qc_fail verdict (audited covariate)
and writes outputs/qc/finalize_report.json (per-part fill + shortfalls).

Output: outputs/archetype_samples.parquet
  [archetype_id, kind, backbone, role, global_index, frame, rank, score,
   dominance_margin, is_isolated, is_primary, dedup_cell, lv95_E, lv95_N
   (+ caption_set, stage_b_set, qc_flag after --finalize)]
CPU-only, thread-capped.
"""
from __future__ import annotations

import os
import sys
import json
import hashlib
import argparse
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B21): every input/output below lives in
# the ANCHOR dir (v1: outputs · v2: outputs_v2_7b); partner backbones come from
# the generation trio; cross-backbone gid translation goes through the
# generation rowmap (v1 rowmap FORBIDDEN on *_v2 rows).
interp_common.require_anchor_variant("build_archetype_samples")
OUT7 = interp_common.anchor_dir()
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(OUT7, "archetype_samples")
ANCHOR = interp_common.anchor_variant()
AXIS_SCORES = os.path.join(OUT7, "axis_atlas", "axis_scores.parquet")
ICA_SCORES = os.path.join(OUT7, "axes_extra", "axes_extra_scores_full.npy")
ICA_ORIENT = os.path.join(OUT7, "axes_extra", "ica_orientation.json")
AA_MIX = os.path.join(OUT7, "archetypes", "archetype_mixture_full.npy")
ATLAS = os.path.join(OUT7, "persistence_atlas", "atlas.parquet")
SUMMARY = os.path.join(OUT7, "cluster_signatures_summary.parquet")
LEIDEN = interp_common.leiden_ref_path(OUT7, interp_common.trio_entry(ANCHOR)[2])
MANIFEST = os.path.join(OUT7, "manifest.parquet")
ALIGNMENT = interp_common.alignment_path()
QC_SCORES = os.path.join(OUT7, "qc", "qc_artifact_scores.npy")
QC_MODEL = os.path.join(OUT7, "qc", "qc_lr_model.npz")
QC_PARQUET = os.path.join(OUT7, "qc", "archetype_qc.parquet")
QC_THRESHOLDS = os.path.join(OUT7, "qc", "qc_thresholds.json")
IMG_DIR = os.path.join(OUT7, "archetype_images")
SAMPLES_OUT = os.path.join(OUT7, "archetype_samples.parquet")
FINALIZE_REPORT = os.path.join(OUT7, "qc", "finalize_report.json")
# generation trio: {variant: (out_dir, tag)} — mode roots are gathered per
# backbone and TRANSLATED into the anchor gid frame
REPORTS = {v: (d, tag) for v, d, tag, _dim, _one
           in interp_common.variant_trio()}

BAND_FRAC = 0.02     # extreme tail band per pole
DEDUP_M = 20.0       # location grid for de-duplication (metres, LV95)
SEED = 0
FILTERED_KINDS = ("axis_pole", "ica_pole", "aa_archetype")


def log(m):
    print(f"[samples] {m}", flush=True)


def _coords():
    m = pd.read_parquet(MANIFEST, columns=["lv95_easting", "lv95_northing"])
    return (m.lv95_easting.to_numpy(np.float64),
            m.lv95_northing.to_numpy(np.float64))


def _dedup_cells(E, N, gid):
    return (np.floor(E[gid] / DEDUP_M).astype(np.int64) * 4_000_000
            + np.floor(N[gid] / DEDUP_M).astype(np.int64))


def _load_qc(no_prefilter):
    """(p_artifact[7.2M] float32, tau) or (None, None) with --no-prefilter."""
    if no_prefilter:
        log("QC PREFILTER DISABLED (--no-prefilter)")
        return None, None
    if not (os.path.exists(QC_SCORES) and os.path.exists(QC_MODEL)):
        raise SystemExit("[samples] qc_artifact_scores.npy / qc_lr_model.npz "
                         "missing — run qc_archetype_images.py train + "
                         "score-full first (or pass --no-prefilter)")
    p = np.asarray(np.load(QC_SCORES, mmap_mode="r"), np.float32)
    tau = float(np.load(QC_MODEL)["tau"])
    if not np.isfinite(tau):
        raise SystemExit("[samples] qc tau is NaN — train gate did not pass")
    log(f"QC prefilter active: tau={tau:.4f} "
        f"(global frac>=tau {float((p >= tau).mean()):.4f})")
    return p, tau


def _pole_select(v, other_max, gi, E, N, n, cap, p_art, tau, aid, kind,
                 role, rows, filtered):
    """Shared extreme-band selector: band -> QC prefilter -> location de-dup ->
    dominance-ordered top-cap. `v` is the (already sign-oriented) score over
    the same index space as `gi` (gi maps position -> 7b global index)."""
    thr = np.quantile(v, 1.0 - BAND_FRAC)
    band = np.flatnonzero(v >= thr)
    n_band = band.size
    if p_art is not None and kind in FILTERED_KINDS:
        keepm = p_art[gi[band]] < tau
        n_excl = int((~keepm).sum())
        band = band[keepm]
        filtered[aid] = {"band": int(n_band), "qc_excluded": n_excl}
    cells = _dedup_cells(E, N, gi[band])
    order = np.argsort(-v[band])
    seen, keep = set(), []
    for idx in order:
        c = int(cells[idx])
        if c in seen:
            continue
        seen.add(c)
        keep.append(idx)
        if len(keep) >= cap * 3:            # enough headroom for isolation
            break
    keep = np.array(keep, np.int64)
    if keep.size == 0:
        log(f"  {aid}: EMPTY after band/QC/dedup — logged, skipped")
        return
    # ISOLATION = DOMINANCE: the target direction is this point's most-extreme
    # one (scale-free + multiplicity-aware). Margin >0 = how clearly it leads.
    margin = v[band[keep]] - other_max[band[keep]]
    iso = margin > 0
    ordsel = np.lexsort((-margin, ~iso))
    sel = keep[ordsel][:cap]
    for rank, k in enumerate(sel):
        g = int(gi[band[k]])
        rows.append({"archetype_id": aid, "kind": kind, "backbone": "7b",
                     "role": role, "global_index": g, "frame": "7b",
                     "rank": rank, "score": float(v[band[k]]),
                     "dominance_margin": float(margin[ordsel][rank]
                                               if rank < len(margin) else
                                               v[band[k]] - other_max[band[k]]),
                     "is_isolated": bool(v[band[k]] > other_max[band[k]]),
                     "is_primary": rank < n,
                     "dedup_cell": int(_dedup_cells(E, N, np.array([g]))[0]),
                     "lv95_E": float(E[g]), "lv95_N": float(N[g])})


def axis_samples(n, cap, E, N, p_art, tau, filtered):
    df = pd.read_parquet(AXIS_SCORES)
    gi = df["global_index_7b"].to_numpy(np.int64)
    axcols = [c for c in df.columns if c.startswith("axis_")]
    Z = df[axcols].to_numpy(np.float32)
    rows = []
    for ai in range(len(axcols)):
        s = Z[:, ai]
        other_max = np.abs(np.delete(Z, ai, axis=1)).max(axis=1)
        for sign, role in ((+1, "+"), (-1, "-")):
            _pole_select(s * sign, other_max, gi, E, N, n, cap, p_art, tau,
                         f"axis{ai + 1:02d}{role}", "axis_pole",
                         f"pole{role}", rows, filtered)
        log(f"axis {ai + 1}/{len(axcols)}: +/- poles sampled (cap {cap})")
    return rows


def ica_samples(n, cap, E, N, p_art, tau, filtered):
    if not os.path.exists(ICA_SCORES):
        log("ica: axes_extra_scores_full.npy missing — skip")
        return []
    if not os.path.exists(ICA_ORIENT):
        raise SystemExit("[samples] ica_orientation.json missing — run "
                         "qc_archetype_images.py annotate first")
    orient = json.load(open(ICA_ORIENT))
    raw = np.load(ICA_SCORES, mmap_mode="r")
    n_rows, n_ax = raw.shape
    Z = np.empty((n_rows, n_ax), np.float32)
    for k in range(n_ax):
        col = np.asarray(raw[:, k], np.float32)
        Z[:, k] = (col - col.mean()) / (col.std() + 1e-9)
    gi = np.arange(n_rows, dtype=np.int64)          # positional = 7b frame
    absZ = np.abs(Z)
    rows = []
    for k in range(n_ax):
        aid_base = f"ica{k + 1:02d}"
        sgn = int(orient.get(aid_base, {}).get("sign", 1))
        s = Z[:, k] * sgn
        other = absZ[:, [j for j in range(n_ax) if j != k]].max(axis=1)
        for sign, role in ((+1, "+"), (-1, "-")):
            _pole_select(s * sign, other, gi, E, N, n, cap, p_art, tau,
                         f"{aid_base}{role}", "ica_pole", f"pole{role}",
                         rows, filtered)
        log(f"ica {k + 1}/{n_ax}: +/- poles sampled (cap {cap}, orient {sgn:+d})")
    return rows


def aa_samples(n, cap, E, N, p_art, tau, filtered):
    if not os.path.exists(AA_MIX):
        log("aa: archetype_mixture_full.npy missing — skip")
        return []
    raw = np.load(AA_MIX, mmap_mode="r")
    n_rows, K = raw.shape
    W = np.asarray(raw, np.float32)
    gi = np.arange(n_rows, dtype=np.int64)
    rows = []
    for k in range(K):
        w = W[:, k]
        other = W[:, [j for j in range(K) if j != k]].max(axis=1)
        _pole_select(w, other, gi, E, N, n, cap, p_art, tau,
                     f"aa{k:02d}", "aa_archetype", "core", rows, filtered)
        log(f"aa {k + 1}/{K}: sampled (cap {cap})")
    del W
    return rows


def _translate_to_anchor(partner, gids):
    """Partner-backbone global indices -> ANCHOR global indices via the
    generation rowmap (confident rows only). Returns {partner_gid: anchor_gid};
    unmapped dropped. v2: direct global_index_<v> columns (exact image_uid
    join). v1: the legacy image_id merge (vith16plus only — the only partner
    the v1 map bridges to modes)."""
    pg = sorted(set(int(g) for g in gids))
    if interp_common.is_v2():
        al = pd.read_parquet(
            ALIGNMENT, columns=[f"global_index_{partner}",
                                f"global_index_{ANCHOR}", "confident"])
        al = al[al["confident"]]
        lut = dict(zip(al[f"global_index_{partner}"].astype(np.int64),
                       al[f"global_index_{ANCHOR}"].astype(np.int64)))
        out = {g: int(lut[g]) for g in pg if g in lut}
        log(f"mode translation ({partner}): {len(out)}/{len(pg)} gids -> "
            f"anchor frame via the v2 rowmap")
        return out
    if partner != "vith16plus":
        raise ValueError(f"v1 mode translation only bridges vith16plus, "
                         f"not {partner}")
    manv = pd.read_parquet(os.path.join(REPORTS[partner][0], "manifest.parquet"),
                           columns=["image_id"])
    iid_v = manv.image_id.iloc[pg]
    al = pd.read_parquet(
        ALIGNMENT, columns=["image_id_vith16plus", "image_id_7b", "confident"])
    al = al[al.confident & al.image_id_vith16plus.isin(set(iid_v))]
    v2seven_iid = dict(zip(al.image_id_vith16plus, al.image_id_7b))
    man7 = pd.read_parquet(MANIFEST, columns=["image_id"])
    want7 = set(v2seven_iid.values())
    mask = man7.image_id.isin(want7)
    iid7_to_gid = dict(zip(man7.image_id[mask],
                           np.flatnonzero(mask.to_numpy())))
    out = {}
    for g, iv in zip(pg, iid_v):
        i7 = v2seven_iid.get(iv)
        if i7 is not None and i7 in iid7_to_gid:
            out[g] = int(iid7_to_gid[i7])
    log(f"mode translation: {len(out)}/{len(pg)} vith gids -> 7b frame "
        f"(non-confident/unmapped dropped: {len(pg) - len(out)})")
    return out


def mode_samples(n, cap, E, N):
    """Per backbone, the pooled mode roots + kNN-neighborhood expansion
    (finishes the deferred TODO). Roots and neighbors are translated to the
    7b frame so the whole parquet is ONE gid keyspace."""
    rows = []
    for fr, (od, tag) in REPORTS.items():
        p = os.path.join(od, "clusterability_report_manifoldnull.json")
        if not os.path.exists(p):
            continue
        g = (json.load(open(p)) or {}).get("gap_statistic") or {}
        roots = g.get("mode_roots_pooled_top50") or []
        if not roots:
            continue
        root_gids = [int(r["global_index"]) for r in roots]
        knn_path = os.path.join(od, f"neighbors_k100_{tag}.npy")
        nbrs = {}
        if os.path.exists(knn_path):
            kn = np.load(knn_path, mmap_mode="r")
            for rg in root_gids:
                nbrs[rg] = [int(x) for x in np.asarray(kn[rg]) if x >= 0]
        else:
            log(f"modes[{fr}]: {os.path.basename(knn_path)} missing — "
                f"roots only, no expansion")
        all_gids = set(root_gids) | {x for v in nbrs.values() for x in v}
        if fr == ANCHOR:
            tr = {g_: g_ for g_ in all_gids}
        elif interp_common.is_v2() or fr == "vith16plus":
            tr = _translate_to_anchor(fr, all_gids)
        else:
            log(f"modes[{fr}]: no translation path — roots skipped")
            continue
        for ri, (r, rg) in enumerate(zip(roots, root_gids)):
            cand = [rg] + nbrs.get(rg, [])
            cand7 = [tr[c] for c in cand if c in tr]
            if not cand7:
                log(f"  mode_{fr}_{ri:02d}: root untranslatable — skipped")
                continue
            cells = _dedup_cells(E, N, np.array(cand7, np.int64))
            seen, take = set(), []
            for g_, c in zip(cand7, cells):
                if int(c) in seen:
                    continue
                seen.add(int(c))
                take.append(g_)
                if len(take) >= cap:
                    break
            for rank, g_ in enumerate(take):
                rows.append({"archetype_id": f"mode_{fr}_{ri:02d}",
                             "kind": "mode", "backbone": fr,
                             "role": "root" if rank == 0 else "neighbor",
                             "global_index": int(g_), "frame": "7b",
                             "rank": rank, "is_isolated": True,
                             "is_primary": rank < n,
                             "score": float(r.get("max_persistence",
                                                  float("nan"))),
                             "dominance_margin": float("nan"),
                             "dedup_cell": int(_dedup_cells(
                                 E, N, np.array([int(g_)]))[0]),
                             "lv95_E": float(E[int(g_)]),
                             "lv95_N": float(N[int(g_)])})
        log(f"modes[{fr}]: {len(roots)} roots expanded (cap {cap})")
    if not rows:
        log("modes: no manifoldnull mode roots found — skip")
    return rows


def community_samples(n, cap, E, N, all_comm=False):
    if not os.path.exists(LEIDEN):
        log("communities: leiden missing — skip")
        return []
    lab = np.load(LEIDEN)
    if all_comm:
        keep_ids = [int(c) for c in np.unique(lab) if c >= 0]
    elif os.path.exists(ATLAS):
        atlas = pd.read_parquet(ATLAS)
        keep_ids = list(atlas.index[atlas.tier != "-"]) if "tier" in atlas else []
    else:
        log("communities: atlas missing — skip")
        return []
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
                         "dominance_margin": float("nan"),
                         "dedup_cell": int(_dedup_cells(E, N,
                                                        np.array([g]))[0]),
                         "lv95_E": float(E[g]), "lv95_N": float(N[g])})
    log(f"communities: {len(keep_ids)} {'(all)' if all_comm else 'persistent'}, "
        f"sampled (cap {cap})")
    return rows


# ------------------------------ finalize ------------------------------------ #
def samples_fingerprint(df):
    """sha1 over sorted 'archetype_id:gid' of the caption_set rows — the Σ
    resume guard (caption_archetypes.stage_synth recomputes the same rule)."""
    sub = df[df.caption_set] if "caption_set" in df else df
    keys = sorted(f"{a}:{int(g)}" for a, g in
                  zip(sub.archetype_id, sub.global_index))
    return hashlib.sha1("\n".join(keys).encode()).hexdigest()


def finalize(n_by_kind, stageb_topk):
    df = pd.read_parquet(SAMPLES_OUT)
    have_jpg = {int(f[:-4]) for f in os.listdir(IMG_DIR)
                if f.endswith(".jpg") and "_pair" not in f
                and f[:-4].isdigit()} if os.path.isdir(IMG_DIR) else set()
    qc_fail = {}
    if os.path.exists(QC_PARQUET) and os.path.exists(QC_THRESHOLDS):
        from qc_archetype_images import apply_rules, load_thresholds
        qcdf = apply_rules(pd.read_parquet(QC_PARQUET), load_thresholds())
        qc_fail = dict(zip(qcdf.gid.astype(np.int64), qcdf.qc_fail))
    else:
        log("finalize: QC metrics/thresholds missing — qc_flag all-pass")
    df["qc_flag"] = df.global_index.map(
        lambda g: bool(qc_fail.get(int(g), False)))
    df["_has_jpg"] = df.global_index.astype(np.int64).isin(have_jpg)
    n_nometric = int((df._has_jpg
                      & ~df.global_index.astype(np.int64)
                      .isin(set(qc_fail))).sum()) if qc_fail else 0
    if n_nometric:
        log(f"finalize: {n_nometric:,} rows have jpg but no QC metrics yet "
            f"(treated as pass — re-run qc metrics for full coverage)")
    caption, stageb, report = [], [], {}
    for aid, g in df.groupby("archetype_id", sort=False):
        kind = g.kind.iloc[0]
        n_target = n_by_kind.get(kind, 100)
        elig = g[g._has_jpg]
        if kind in FILTERED_KINDS:
            elig = elig[~elig.qc_flag]
        elig = elig.sort_values("rank")
        cset = elig.head(n_target)
        bset = cset.head(stageb_topk)
        caption.extend(cset.index)
        stageb.extend(bset.index)
        report[str(aid)] = {
            "kind": str(kind), "n_candidates": int(len(g)),
            "n_jpg": int(g._has_jpg.sum()),
            "n_qc_fail": int((g._has_jpg & g.qc_flag).sum()),
            "n_caption": int(len(cset)), "n_stage_b": int(len(bset)),
            "n_target": int(n_target),
            "shortfall": bool(len(cset) < 0.6 * n_target)}
    df["caption_set"] = df.index.isin(set(caption))
    df["stage_b_set"] = df.index.isin(set(stageb))
    df = df.drop(columns=["_has_jpg"])
    tmp = SAMPLES_OUT + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, SAMPLES_OUT)
    short = {k: v for k, v in report.items() if v["shortfall"]}
    fp = samples_fingerprint(df)
    summary = {"fingerprint": fp,
               "n_parts": len(report),
               "n_caption_total": int(df.caption_set.sum()),
               "n_caption_distinct_gids": int(
                   df.loc[df.caption_set, "global_index"].nunique()),
               "n_stage_b_total": int(df.stage_b_set.sum()),
               "n_stage_b_distinct_gids": int(
                   df.loc[df.stage_b_set, "global_index"].nunique()),
               "n_shortfall_parts": len(short),
               "shortfall_parts": short, "parts": report}
    json.dump(summary, open(FINALIZE_REPORT, "w"), indent=2)
    log(f"finalize: caption_set {summary['n_caption_total']:,} rows "
        f"({summary['n_caption_distinct_gids']:,} gids), stage_b_set "
        f"{summary['n_stage_b_total']:,} rows "
        f"({summary['n_stage_b_distinct_gids']:,} gids), "
        f"shortfall parts {len(short)} -> {FINALIZE_REPORT}")
    log(f"finalize: samples_fingerprint {fp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-axis", type=int, default=300)
    ap.add_argument("--cap-axis", type=int, default=400)
    ap.add_argument("--n-ica", type=int, default=200)
    ap.add_argument("--cap-ica", type=int, default=260)
    ap.add_argument("--n-comm", type=int, default=100)
    ap.add_argument("--cap-comm", type=int, default=150)
    ap.add_argument("--n-aa", type=int, default=150)
    ap.add_argument("--cap-aa", type=int, default=200)
    ap.add_argument("--n-mode", type=int, default=100)
    ap.add_argument("--cap-mode", type=int, default=120)
    ap.add_argument("--stageb-topk", type=int,
                    default=int(os.environ.get("STAGEB_TOPK", 40)))
    ap.add_argument("--all-communities", action="store_true",
                    help="sample ALL Leiden communities, not just the atlas tier")
    ap.add_argument("--no-prefilter", action="store_true",
                    help="disable the QC p_artifact prefilter (diagnostic only)")
    ap.add_argument("--finalize", action="store_true",
                    help="set caption_set/stage_b_set/qc_flag on the existing "
                         "parquet (run AFTER extraction + qc metrics)")
    a = ap.parse_args()
    n_by_kind = {"axis_pole": a.n_axis, "ica_pole": a.n_ica,
                 "community": a.n_comm, "aa_archetype": a.n_aa,
                 "mode": a.n_mode}
    if a.finalize:
        finalize(n_by_kind, a.stageb_topk)
        return
    E, N = _coords()
    p_art, tau = _load_qc(a.no_prefilter)
    filtered = {}
    rows = (axis_samples(a.n_axis, a.cap_axis, E, N, p_art, tau, filtered)
            + ica_samples(a.n_ica, a.cap_ica, E, N, p_art, tau, filtered)
            + community_samples(a.n_comm, a.cap_comm, E, N,
                                all_comm=a.all_communities)
            + aa_samples(a.n_aa, a.cap_aa, E, N, p_art, tau, filtered)
            + mode_samples(a.n_mode, a.cap_mode, E, N))
    df = pd.DataFrame(rows)
    # single gid keyspace: a gid must never appear under two frames
    ff = df.groupby("global_index").frame.nunique()
    assert (ff <= 1).all(), \
        f"gid keyspace collision: {ff[ff > 1].index.tolist()[:10]}"
    assert (df.frame == "7b").all(), "non-7b frame rows survived translation"
    tmp = SAMPLES_OUT + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, SAMPLES_OUT)
    log(f"wrote {SAMPLES_OUT}: {len(df):,} rows, "
        f"{df.archetype_id.nunique()} archetypes, "
        f"{df.global_index.nunique():,} distinct gids")
    if filtered:
        tot = sum(v["qc_excluded"] for v in filtered.values())
        worst = sorted(filtered.items(),
                       key=lambda kv: -kv[1]["qc_excluded"])[:8]
        log(f"QC prefilter excluded {tot:,} band candidates; heaviest: "
            + ", ".join(f"{k} {v['qc_excluded']}/{v['band']}"
                        for k, v in worst))
    summ = (df.groupby(["kind", "archetype_id"]).size()
            .groupby("kind").agg(["count", "mean", "min", "max"]))
    log(f"per-kind archetypes x sample size:\n{summ}")
    iso = df[df.kind.isin(("axis_pole", "ica_pole"))] \
        .groupby("archetype_id").is_isolated.mean()
    if len(iso):
        log(f"pole isolation fraction: median {iso.median():.2f} "
            f"(min {iso.min():.2f})")


if __name__ == "__main__":
    main()

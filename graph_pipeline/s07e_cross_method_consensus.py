"""
Step 07e: Cross-Method / Cross-Backbone / Cross-Paradigm Consensus  (standalone)
================================================================================
Answers the central question: *which communities persist across ALL the
representations AND clustering paradigms*. The agreement set spans both DINOv3
backbones (a comparison axis, NOT separate pipelines), every DR kind and scale
(diagnostic baselines, never promoted), the seed grid, AND — co-equally — the
non-graph clustering paradigms: HDBSCAN (density, s09) and the soft-mixture argmax
(probabilistic, s09c). Clusters whose members stay together across these distinct
latent spaces and paradigms are the strong candidate landscape signatures; ones
that appear in only one configuration or one paradigm are artifacts. Disagreement
between paradigms is informative, not noise (a graph-connected but not
density-coherent, or modally diffuse, community is a fragile gradient slice).

Method (defensible, chance-aware, no dense N^2 over 7.2M):
  * Discover every reference-config Leiden labeling across all variant output
    dirs and DR tags (optionally all seeds), plus the co-equal paradigm labelings.
    Each is realigned to the ANCHOR's image_id order before comparison, so the two
    DINOv3 backbones (DIFFERENT global_index spaces / image sets — 7,215,142 vs
    7,215,436) are compared on their SHARED image_ids, never positionally. Frames
    absent from a labeling become distinct singletons (they never co-cluster).
  * Pick an ANCHOR clustering (default: active variant + pca{REF_PCA} + seed0).
  * For each anchor cluster, sample <= ``per_cluster`` members and measure the
    CONSENSUS (co-association): the mean fraction of the OTHER labelings in which
    those members still co-cluster. 1.0 == always travel together across every
    backbone/DR; low == artifact of one configuration.
  * Chance-aware reporting (audit F5): raw co-association is NOT chance-corrected, and
    pooling it over labelings of wildly different granularity (HDBSCAN EOM = 2-5
    mega-clusters with chance co-association ~0.5; leaf = 94-98% noise singletons with
    chance ~0) makes one blended scalar uninterpretable and the ">=0.8" bar structurally
    unreachable. So we (a) flag degenerate, non-comparable-granularity labelings and
    EXCLUDE them from the primary pooled number (``consensus_co_association`` is now the
    comparable-granularity subset; the old pooled value survives as
    ``consensus_overall_all_methods``), (b) report co-association PER AXIS
    (Leiden×DR same-backbone, cross-backbone Leiden, density, soft), and (c) report a
    chance-corrected AMI(anchor, method) per axis in a ``*_methods.parquet`` sidecar.
  * Also report, per anchor cluster, the mean best-match Jaccard and the
    bidirectional (split+merge-penalizing) stability against each method, so you
    can see *which* methods agree.

Cross-variant alignment (B6, 2026-07-16): the hub key is DETECTED from the rowmap
parquet itself — ``image_uid`` (v2 map, build_cross_variant_rowmap_v2.py) or
``image_id_vith16plus`` (v1 map) — never hardcoded; v2 maps translate by row
POSITION (global_index_<variant>) because v2 ``image_id`` is non-unique across
providers. With any *_v2 variant involved, a cross-variant run WITHOUT
CROSS_VARIANT_ALIGNMENT raises (same-N manifests make the positional fallback a
full-coverage scramble — the pre-F8 class). Cross-backbone Leiden consensus/AMI
is reported PER PARTNER VARIANT; one-directional control backbones (aim_v2, D17)
are excluded from every pooled/headline number and reported falsifier-only.

NOT wired into run_pipeline STEPS — run explicitly:
    conda run -n baukultur_vpr python -m s07e_cross_method_consensus
    python s07e_cross_method_consensus.py --per-cluster 1000 --include-seeds

Output: cross_method_consensus.parquet  (one row per anchor cluster).
"""

from __future__ import annotations

import os
import re
import sys
import glob
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor


def _res_str(res):
    return f"{res:.2f}".replace(".", "")


def discover_labelings(include_seeds: bool):
    """Find reference-config Leiden labelings across all variants and DR tags.

    Returns list of dicts {variant, tag, seed, key, path}. Uses the reference
    k/graph/resolution so we compare the SAME clustering question across methods;
    DR tag and backbone are what vary.
    """
    rs = _res_str(config.REF_RES)
    seed_glob = "*" if include_seeds else str(config.REF_SEED)
    pat = re.compile(
        rf"^leiden_(?P<tag>.+)_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed(?P<seed>\d+)\.npy$")
    found = []
    for variant, d in config.all_variant_output_dirs().items():
        for p in glob.glob(os.path.join(d, "leiden_*.npy")):
            m = pat.match(os.path.basename(p))
            if not m:
                continue
            seed = int(m.group("seed"))
            if not include_seeds and seed != config.REF_SEED:
                continue
            tag = m.group("tag")
            found.append({"variant": variant, "tag": tag, "seed": seed,
                          "key": f"{variant}:{tag}:s{seed}", "path": p})
    return sorted(found, key=lambda r: r["key"])


def _noise_to_singletons(labels):
    """Map HDBSCAN noise (-1) to DISTINCT negative ids so two noise points never
    'co-cluster' (noise is not a cluster). Real labels (>= 0) pass through."""
    labels = np.asarray(labels)
    noise = labels < 0
    if not noise.any():
        return labels
    out = labels.astype(np.int64).copy()
    out[noise] = -1 - np.arange(int(noise.sum()), dtype=np.int64)
    return out


_IID_CACHE = {}
_ALIGNMENT_CACHE = {"df": None, "path": None, "hub_col": None}

# One-directional control backbones (D17 / PREREG_AMENDMENTS #4): AIM did not
# clear the peer probe bar, so its readings may FALSIFY (modes on AIM = strong
# evidence against) but may NOT be cited as positive confirmation. Methods from
# these variants are excluded from the pooled/comparable headline consensus and
# reported on their own per-partner axis, flagged one_directional in the sidecar.
ONE_DIRECTIONAL_VARIANTS = ("aim_v2",)


def _alignment_df():
    """The cross-variant row-alignment map (2026-06-05 fix), or None.

    Positional image_ids are SCRAMBLED across variants (the per-variant extractors
    wrote different within-shard row orders: 7b unified shards are batch-blocked-48,
    vith is pair-interleaved), so the raw image_id join compared DIFFERENT physical
    images across backbones. Set env CROSS_VARIANT_ALIGNMENT to a verified rowmap
    parquet to translate every variant's ids into the hub key space. Two map
    generations are supported, detected from the parquet's own columns (B6 fix —
    the hub is no longer hardcoded):
      * v1 (scripts/one_off/build_cross_variant_rowmap.py): hub = vith16plus,
        key column ``image_id_vith16plus`` (exact-coords criterion).
      * v2 (scripts/one_off/build_cross_variant_rowmap_v2.py): key column
        ``image_uid`` (exact image_uid join, hub=7b_v2, confident-by-construction).
    A map with neither key column is refused (never guessed).
    UNSET = legacy positional behavior — allowed only for v1 variants (see
    ``_require_alignment_for_cross_variant``); byte-identical to before the fix."""
    p = os.environ.get("CROSS_VARIANT_ALIGNMENT")
    if not p:
        return None
    if _ALIGNMENT_CACHE["path"] != p:
        df = pd.read_parquet(p)
        if "image_uid" in df.columns:
            hub_col = "image_uid"                       # v2 map (generation-scoped key)
            # VERIFY-2 (a)1: a wrong-MILESTONE v2 map is a same-N full-coverage
            # positional scramble with no other failure mode. Refuse any v2 map
            # whose stamped provenance disagrees with the active milestone.
            try:
                import pyarrow.parquet as pq
                meta = pq.read_schema(p).metadata or {}
            except Exception:
                meta = {}
            map_ms = (meta.get(b"rowmap_milestone") or b"").decode() or None
            active_ms = getattr(config, "V2_MILESTONE", "") or "M1"
            if map_ms is None:
                raise RuntimeError(
                    f"[s07e] v2 alignment map {p} carries NO rowmap_milestone "
                    f"provenance metadata — rebuild it with the current "
                    f"build_cross_variant_rowmap_v2.py (unstamped maps are "
                    f"refused: a wrong-milestone map scrambles positional "
                    f"translation silently at the same N).")
            if map_ms != (active_ms or "M1"):
                raise RuntimeError(
                    f"[s07e] alignment map {p} was built for milestone "
                    f"{map_ms!r} but V2_MILESTONE={active_ms!r} is active — "
                    f"wrong-milestone positional translation is forbidden "
                    f"(VERIFY-2 (a)1). Rebuild the rowmap for this milestone.")
        elif "image_id_vith16plus" in df.columns:
            hub_col = "image_id_vith16plus"             # v1 map (hub = vith16plus)
        else:
            raise RuntimeError(
                f"[s07e] alignment map {p} has neither 'image_uid' (v2) nor "
                f"'image_id_vith16plus' (v1) — unknown rowmap schema; refusing to "
                f"guess a hub key (columns: {list(df.columns)})")
        if "confident" not in df.columns:
            raise RuntimeError(f"[s07e] alignment map {p} lacks the 'confident' "
                               f"column — not a rowmap artifact")
        _ALIGNMENT_CACHE["df"] = df
        _ALIGNMENT_CACHE["path"] = p
        _ALIGNMENT_CACHE["hub_col"] = hub_col
        n = len(df)
        nc = int(df["confident"].sum())
        print(f"[s07e] cross-variant alignment ACTIVE: {p} "
              f"(hub key={hub_col}, {n:,} hub rows, {nc:,} confident)")
    return _ALIGNMENT_CACHE["df"]


def _require_alignment_for_cross_variant(variants_involved, anchor_variant):
    """B6 hard guard (F8-repeat class): a cross-variant comparison MUST go through
    the verified rowmap whenever any *_v2 variant is involved. In v2 all three
    manifests have the SAME N, so the legacy positional fallback would produce a
    full-coverage scrambled cross-backbone comparison (the exact pre-F8 ~13x
    understatement) with no length mismatch to save us — raise, never positional.
    v1-only cross-variant runs keep the legacy fallback but warn loudly."""
    cross = sorted(v for v in variants_involved if v != anchor_variant)
    if not cross or _alignment_df() is not None:
        return
    v2_involved = ([v for v in variants_involved if v.endswith("_v2")]
                   + (["<active:" + config.VARIANT + ">"]
                      if config.VARIANT.endswith("_v2") else []))
    if v2_involved:
        raise RuntimeError(
            f"[s07e] cross-variant comparison ({sorted(variants_involved)}) with a "
            f"v2 variant involved ({v2_involved}) but CROSS_VARIANT_ALIGNMENT is "
            f"UNSET. Positional image_id joins are FORBIDDEN here: the v2 manifests "
            f"share the same N, so the fallback would silently compare scrambled "
            f"rows (F8 class). Build the v2 rowmap "
            f"(scripts/one_off/build_cross_variant_rowmap_v2.py -> "
            f"outputs_v2_7b/cross_variant_alignment.parquet) and export "
            f"CROSS_VARIANT_ALIGNMENT=<that parquet>. The v1 rowmap is forbidden "
            f"on v2 rows.")
    print(f"[s07e] WARNING: cross-variant labelings {cross} compared WITHOUT the "
          f"alignment map (legacy v1 positional behavior). Set "
          f"CROSS_VARIANT_ALIGNMENT for the corrected join.")


def _apply_alignment(variant, iids):
    """Translate a variant's positional image_ids into the hub key space.

    Rows without a confident mapping become DISTINCT placeholders (prefixed by the
    variant so they can never match a row of another backbone — the correspondence
    is unknown, so they must not co-cluster cross-variant; within one variant the
    placeholder is deterministic, so same-variant labelings still align exactly)."""
    amap = _alignment_df()
    if amap is None:
        return iids
    hub = _ALIGNMENT_CACHE["hub_col"]
    if hub == "image_id_vith16plus" and variant == "vith16plus":
        return np.asarray(iids)             # v1 map: the hub IS vith16plus
    gi_col = f"global_index_{variant}"
    if gi_col in amap.columns:
        # v2 map: translate by ROW POSITION (global_index_<variant>), never by
        # image_id VALUE — v2 keeps the v1 `image_id` column for its readers, but
        # it is known non-unique across providers (B13), so a value join could
        # silently collapse colliding rows. ``iids`` must be the full manifest
        # (or a manifest-ordered full-length parquet column): position i == row i.
        n = len(iids)
        sub = amap.loc[amap["confident"], [gi_col, hub]]
        pos = sub[gi_col].to_numpy(dtype=np.int64)
        if pos.size and int(pos.max()) >= n:
            raise RuntimeError(
                f"[s07e] alignment map row index {int(pos.max())} >= array length "
                f"{n} for variant {variant!r} — the id array is not the full "
                f"manifest in row order (positional translation contract broken).")
        # v2 full-coverage contract: the rowmap is an inner join that hard-fails
        # on asymmetry, so map-N MUST equal manifest-N for every variant. A
        # shorter map at the same tag means it was built over a different
        # (earlier-milestone / partial) manifest — refuse (VERIFY-2 (a)1).
        if len(amap) != n:
            raise RuntimeError(
                f"[s07e] alignment map has {len(amap):,} rows but variant "
                f"{variant!r} manifest has {n:,} — map built over a different "
                f"manifest generation/milestone; positional translation refused.")
        vals = np.array([f"__unaligned__{variant}__{i}" for i in range(n)],
                        dtype=object)
        vals[pos] = sub[hub].to_numpy()
        return vals.astype(str)
    col = f"image_id_{variant}"
    if col not in amap.columns:
        if variant.endswith("_v2"):
            raise RuntimeError(
                f"[s07e] alignment map lacks column {col} for v2 variant "
                f"{variant!r} — wrong-generation rowmap? (v1 map on v2 rows is "
                f"forbidden; rebuild with build_cross_variant_rowmap_v2.py)")
        print(f"[s07e] WARNING: {col} not in alignment map — ALL {variant} rows "
              f"treated as unaligned (never silently positional).")
        return np.array([f"__unaligned__{variant}__{i}" for i in range(len(iids))])
    sub = amap.loc[amap["confident"] & amap[col].notna(), [col, hub]]
    s = pd.Series(sub[hub].to_numpy(), index=sub[col].to_numpy())
    s = s[~s.index.duplicated(keep="first")]
    vals = s.reindex(iids).to_numpy()
    miss = pd.isna(vals)
    if miss.any():
        idx = np.nonzero(miss)[0]
        vals = vals.astype(object)
        vals[idx] = [f"__unaligned__{variant}__{i}" for i in idx]
    return vals.astype(str)


def _variant_image_ids(variant):
    """image_id array in a variant's manifest (positional) order — the key used to
    realign every labeling of that variant to the anchor across backbones. When
    CROSS_VARIANT_ALIGNMENT is set, ids are translated into the hub id space first
    (see _apply_alignment); unset keeps the legacy positional ids."""
    if variant not in _IID_CACHE:
        d = config.all_variant_output_dirs()[variant]
        iids = pd.read_parquet(
            os.path.join(d, "manifest.parquet"), columns=["image_id"])["image_id"].to_numpy()
        _IID_CACHE[variant] = _apply_alignment(variant, iids)
    return _IID_CACHE[variant]


def _align_to(anchor_iids, src_iids, src_labels):
    """Reindex a labeling onto the anchor's image_id order. image_ids absent from the
    source become DISTINCT singletons (a far-negative range that cannot collide with
    HDBSCAN noise singletons) so a frame the other backbone never saw never appears to
    'co-cluster' with anything."""
    s = pd.Series(np.asarray(src_labels), index=np.asarray(src_iids))
    s = s[~s.index.duplicated(keep="first")]            # image_id is unique; guard anyway
    vals = s.reindex(anchor_iids).to_numpy()
    miss = pd.isna(vals)
    out = np.empty(len(vals), dtype=np.int64)
    out[~miss] = vals[~miss].astype(np.int64)
    if miss.any():
        out[miss] = -(1 << 40) - np.arange(int(miss.sum()), dtype=np.int64)
    return out


def _paradigm_variants():
    """Variants that would contribute paradigm labelings (existence check only —
    cheap, used by the B6 alignment guard BEFORE any parquet is loaded)."""
    out = set()
    for variant, ddir in config.all_variant_output_dirs().items():
        if (os.path.exists(os.path.join(ddir, "hdbscan_pointwise_labels.parquet"))
                or glob.glob(os.path.join(ddir, "softmix_pointwise_*.parquet"))):
            out.add(variant)
    return out


def discover_paradigm_labelings():
    """Co-equal NON-Leiden clustering paradigms as labelings: HDBSCAN (density, s09)
    and the soft-mixture argmax (probabilistic, s09c), across every variant. These make
    the consensus measure agreement ACROSS PARADIGMS, not just Leiden x DR x seed — the
    cross-paradigm robustness the whole program is about. Each carries its image_id so
    it realigns to the anchor (the parquets store image_id per row).
    """
    # GENERATOR (2026-09-02, v2 OOM): the list version held every parquet's
    # 16.5M-row id strings (~2 GB each, 6 alive) plus all 60 raw label columns
    # for the whole alignment loop (~20 GB) — one parquet is resident at a time
    # now, only its id + label columns are read, and each entry is dropped by the
    # caller right after alignment. Same entries, same order, same values.
    import pyarrow.parquet as pq
    for variant, ddir in config.all_variant_output_dirs().items():
        hp = os.path.join(ddir, "hdbscan_pointwise_labels.parquet")
        if os.path.exists(hp):
            names = pq.ParquetFile(hp).schema_arrow.names
            cols = [c for c in names if c.startswith("hdbscan_")]
            hdb = pd.read_parquet(hp, columns=(["image_id"] if "image_id" in names else []) + cols)
            # parquet-borne image_ids are positional too -> same hub translation
            iid = (_apply_alignment(variant, hdb["image_id"].to_numpy())
                   if "image_id" in hdb.columns else _variant_image_ids(variant))
            for col in cols:
                yield {"key": f"{variant}:density:{col}", "iids": iid,
                       "labels": _noise_to_singletons(hdb[col].to_numpy())}
            del hdb, iid
        for sp in glob.glob(os.path.join(ddir, "softmix_pointwise_*.parquet")):
            names = pq.ParquetFile(sp).schema_arrow.names
            cols = [c for c in names if c.endswith("_label")]
            sm = pd.read_parquet(sp, columns=(["image_id"] if "image_id" in names else []) + cols)
            iid = (_apply_alignment(variant, sm["image_id"].to_numpy())
                   if "image_id" in sm.columns else _variant_image_ids(variant))
            for col in cols:
                yield {"key": f"{variant}:softmix:{col[:-6]}", "iids": iid,
                       "labels": sm[col].to_numpy()}
            del sm, iid


def _classify_method(key, anchor_variant):
    """(paradigm, axis) for a labeling key (audit F5: report consensus PER AXIS, not as
    one pooled scalar that blends incomparable granularities). Cross-backbone Leiden
    is split PER PARTNER VARIANT (WSF_READINESS rigor major): pooling would let the
    one-directional AIM control contaminate the headline; the per-partner axes keep
    '7b_v2/native4096 vs vjepa2_v2/native1664' and '... vs aim_v2/native4096'
    separately quotable (tags collide in v2 — disambiguate by VARIANT, never tag)."""
    parts = key.split(":")
    variant = parts[0]
    kind = parts[1] if len(parts) > 1 else ""
    if kind == "density":
        return "density", "density"
    if kind == "softmix":
        return "softmix", "softmix"
    # leiden labeling key = "{variant}:{tag}:s{seed}"
    if variant != anchor_variant:
        return "leiden", f"leiden_cross_backbone__{variant}"
    rep = "native" if kind.startswith("native") else "dr"
    return "leiden", f"leiden_same_backbone_{rep}"


def _granularity(labels_s):
    """(n_real_clusters, singleton_frac) over the sample. real cluster = a label with
    >= 2 members; singletons = noise / missing-frame placeholders. Used to flag the
    degenerate HDBSCAN labelings (EOM 2-5 mega-clusters → n_real tiny; leaf 94-98% noise
    → singleton_frac ~ 1) that pollute the pooled co-association (audit F5)."""
    _, counts = np.unique(np.asarray(labels_s), return_counts=True)
    n_total = int(np.asarray(labels_s).size)
    return int(np.sum(counts >= 2)), float(np.sum(counts == 1) / max(n_total, 1))


def _coassoc_streamed(labelings_s, anchor_s):
    """rigor.co_association_stability(labelings_s, anchor_s, arange(m)) computed ONE
    labeling at a time instead of stacking all R labelings into an (R, m) int64
    matrix (8 GB per pool at v2's 62 x 16.5M — the s07e OOM of 2026-09-02).
    Arithmetic identical: per ref cluster, mean over labelings of
    sum(C(group,2)) / C(mc,2). rigor.py is left untouched (battery-pinned);
    equivalence is asserted by scripts/one_off/test_s07e_streamed_coassoc.py."""
    ref = np.asarray(anchor_s)
    ids, inv = np.unique(ref, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(ids) + 1))
    acc = np.zeros(len(ids), dtype=np.float64)
    R = len(labelings_s)
    for lab in labelings_s:
        lab = np.asarray(lab)
        for k in range(len(ids)):
            members = order[bounds[k]:bounds[k + 1]]
            mc = members.size
            if mc < 2:
                continue
            _, cnt = np.unique(lab[members], return_counts=True)
            acc[k] += (cnt * (cnt - 1) / 2.0).sum() / (mc * (mc - 1) / 2.0)
    out = {}
    for k, rid in enumerate(ids):
        mc = bounds[k + 1] - bounds[k]
        out[rid] = 1.0 if mc < 2 else float(acc[k] / R)
    return out


def _ami_fast(a, b):
    """adjusted_mutual_info_score(a, b) (arithmetic mean normaliser, natural log —
    sklearn defaults) with the expected-MI loop skipped for SINGLETON columns of
    `b`. sklearn's EMI is a Cython double loop over R x C contingency cells; with
    noise mapped to distinct singletons a leaf-HDBSCAN labeling has C ~ 13.7M and
    the loop takes ~1,000 s per labeling at R=324 (days at the raw R=194,577) —
    the 2026-09-02 s07e hang. For a column with b_j = 1 the only outcomes are
    n_ij in {0, 1}, P(n_ij = 1) = a_i / N, so its EMI contribution is exactly
    sum_i (a_i/N) * (1/N) * log(N / a_i) — the same for every singleton column.
    sklearn's own EMI is used for the non-singleton columns, so the result equals
    sklearn to floating-point precision (asserted by
    scripts/one_off/test_s07e_ami_fast.py)."""
    from scipy import sparse
    from sklearn.metrics.cluster._expected_mutual_info_fast import expected_mutual_information
    from sklearn.metrics.cluster import mutual_info_score

    def entropy(x):  # sklearn.metrics.cluster.entropy (deprecated 1.8): natural-log label entropy
        _, cnt = np.unique(x, return_counts=True)
        pi = cnt.astype(np.float64); tot = pi.sum()
        return float(-np.sum((pi / tot) * (np.log(pi) - np.log(tot)))) if pi.size > 1 else 0.0
    a = np.asarray(a); b = np.asarray(b)
    n = a.size
    ai_ids, ai = np.unique(a, return_inverse=True)
    bj_ids, bj = np.unique(b, return_inverse=True)
    R, C = ai_ids.size, bj_ids.size
    if R == 1 and C == 1:
        return 1.0
    cont = sparse.coo_matrix((np.ones(n, dtype=np.int64), (ai, bj)), shape=(R, C)).tocsr()
    cont.sum_duplicates()
    mi = mutual_info_score(None, None, contingency=cont)
    a_sz = np.asarray(cont.sum(axis=1)).ravel().astype(np.int64)
    b_sz = np.asarray(cont.sum(axis=0)).ravel().astype(np.int64)
    single = b_sz == 1
    n_single = int(single.sum())
    emi = 0.0
    if (~single).any():
        sub = cont[:, np.nonzero(~single)[0]]
        # EMI depends on the FULL a_i marginals and N: pad the reduced contingency
        # with one synthetic column holding the singleton mass so a_i and N are
        # unchanged, then subtract that column's exact analytic contribution.
        if n_single:
            pad = (a_sz - np.asarray(sub.sum(axis=1)).ravel()).astype(np.int64)
            sub = sparse.hstack([sub, sparse.csr_matrix(pad[:, None])]).tocsr()
            emi_pad = expected_mutual_information(sub, n)
            # analytic contribution of a column of size m = n_single
            m = n_single
            emi_col = _emi_single_column(a_sz, n, m)
            emi = emi_pad - emi_col
        else:
            emi = expected_mutual_information(sub, n)
    if n_single:
        emi += n_single * float(np.sum((a_sz / n) * (1.0 / n) * np.log(n / a_sz)))
    h_a, h_b = entropy(a), entropy(b)
    denom = 0.5 * (h_a + h_b) - emi
    if abs(denom) < np.finfo(float).eps:
        return 1.0 if abs(mi - emi) < np.finfo(float).eps else 0.0
    return float((mi - emi) / denom)


def _emi_single_column(a_sz, n, m):
    """Exact EMI contribution of ONE contingency column of size m under the
    hypergeometric null (sklearn's formula restricted to that column)."""
    from scipy.special import gammaln
    a_sz = np.asarray(a_sz, dtype=np.int64)
    tot = 0.0
    lg_n = gammaln(n + 1)
    for a in a_sz:
        lo = max(1, a + m - n); hi = min(a, m)
        if hi < lo:
            continue
        nij = np.arange(lo, hi + 1, dtype=np.int64)
        term1 = nij / n * np.log(n * nij / (a * m))
        logp = (gammaln(a + 1) + gammaln(m + 1) + gammaln(n - a + 1) + gammaln(n - m + 1)
                - lg_n - gammaln(nij + 1) - gammaln(a - nij + 1) - gammaln(m - nij + 1)
                - gammaln(n - a - m + nij + 1))
        tot += float(np.sum(term1 * np.exp(logp)))
    return tot


def _subset_consensus(labelings_s, anchor_s, ident):
    """Co-association of the anchor clusters over a SUBSET of labelings (empty -> {})."""
    return _coassoc_streamed(labelings_s, anchor_s) if labelings_s else {}


def run(anchor_variant=None, anchor_tag=None, per_cluster=None,
        include_seeds=False, include_paradigms=True, seed=None,
        jaccard_cap=2000):
    # per_cluster=None => use ALL members of each anchor cluster. Co-association is
    # computed per labeling via group sizes (O(m), the sum of C(size,2) over the
    # labeling's groups), NOT an O(m^2) pair matrix — so full membership is cheap and
    # there is no need to subsample. Set a number only to cap pathological cases.
    # jaccard_cap: the per-method best-match-Jaccard/bidirectional loop is CAPPED
    # (default 2000 members per anchor cluster) — its contingency vs singleton-heavy
    # labelings is the ~37 GB/labeling hazard at full v2 N (WSF_READINESS rigor
    # major); rigor.best_match_jaccard is also sparse-safe now, so None = full.
    seed = config.RANDOM_STATE if seed is None else seed
    labelings = discover_labelings(include_seeds)
    if not labelings:
        print("[s07e] no reference-config Leiden labelings found; nothing to do.")
        return None

    anchor_variant = anchor_variant or config.VARIANT
    anchor_tag = anchor_tag or config.active_reduction_tag()
    anchor_key = f"{anchor_variant}:{anchor_tag}:s{config.REF_SEED}"
    by_key = {r["key"]: r for r in labelings}
    if anchor_key not in by_key:
        anchor_key = labelings[0]["key"]
        print(f"[s07e] requested anchor not found; using {anchor_key}")
    print(f"[s07e] anchor = {anchor_key}")
    print(f"[s07e] {len(labelings)} labelings: {[r['key'] for r in labelings]}")

    anchor_rec = by_key[anchor_key]

    # B6 hard guard BEFORE any cross-variant join is attempted: *_v2 + cross-variant
    # + no verified rowmap = raise (positional joins are the F8 class; in v2 all
    # manifests share N so no length check saves us).
    involved = {r["variant"] for r in labelings}
    if include_paradigms:
        involved |= _paradigm_variants()
    _require_alignment_for_cross_variant(involved, anchor_rec["variant"])
    anchor = np.load(anchor_rec["path"])
    n = anchor.shape[0]
    anchor_iids = _variant_image_ids(anchor_rec["variant"])
    if anchor_iids.shape[0] != n:
        print(f"[s07e] anchor manifest length {anchor_iids.shape[0]} != labels {n}; abort.")
        return None

    # Realign every other labeling onto the ANCHOR's image_id order. This is what makes
    # the comparison CROSS-BACKBONE: the two backbones have different global_index spaces
    # / image sets, so positional comparison is wrong — image_id is the stable key.
    usable = []
    for r in labelings:
        if r["key"] == anchor_key:
            continue
        lab = np.load(r["path"])
        src_iids = _variant_image_ids(r["variant"])
        if src_iids.shape[0] != lab.shape[0]:
            print(f"[s07e] skip {r['key']}: manifest {src_iids.shape[0]} != labels {lab.shape[0]}")
            continue
        usable.append((r, _align_to(anchor_iids, src_iids, lab)))

    # Co-equal paradigms (HDBSCAN density, soft-mixture), realigned by image_id too.
    if include_paradigms:
        para = []
        for pr in discover_paradigm_labelings():
            if np.asarray(pr["iids"]).shape[0] != np.asarray(pr["labels"]).shape[0]:
                print(f"[s07e] skip paradigm {pr['key']}: iid/label length mismatch")
                continue
            aligned = _align_to(anchor_iids, pr["iids"], pr["labels"])
            pr = {"key": pr["key"]}          # release the id strings + raw labels
            usable.append((pr, aligned))
            para.append(pr["key"])
        if para:
            print(f"[s07e] + {len(para)} cross-paradigm methods: {para}")

    if not usable:
        print("[s07e] no other methods to compare to the anchor; nothing to do.")
        return None
    n_cross = sum(1 for r, _ in usable if r["key"].split(":")[0] != anchor_rec["variant"])
    print(f"[s07e] {len(usable)} methods aligned to anchor by image_id "
          f"({n_cross} from the OTHER backbone)")

    # FRAGMENT FLOOR (F12, CLUSTER_MIN_SIZE): the anchor's sub-floor fragments are
    # never candidates (s14 leaves them NaN), yet every per-cluster loop below ran
    # over ALL raw anchor labels (194,577 at v2) and the chance-corrected AMI ran
    # at R=194,577 x C~13.7M — a multi-day hang (2026-09-02). Restrict the anchor
    # AND every aligned labeling to the rows of effective communities; report it.
    _keep, _ids, _inv, _nd = rigor.effective_partition(anchor)
    fragment_floor = {"cluster_min_size": rigor.cluster_min_size(),
                      "n_effective_communities": int(len(_ids)),
                      "n_rows_excluded": int(_nd), "n_rows_total": int(n)}
    if _nd:
        print(f"[s07e] fragment floor {fragment_floor['cluster_min_size']}: "
              f"{len(_ids):,} communities kept, {_nd:,} sub-floor rows excluded")
        anchor = anchor[_keep]
        anchor_iids = anchor_iids[_keep]
        usable = [(r, lab[_keep]) for r, lab in usable]
        n = anchor.shape[0]

    # Use ALL members per anchor cluster (per_cluster=None); cap only if requested.
    rng = np.random.default_rng(seed)
    parts = []
    for cid in np.unique(anchor):
        members = np.nonzero(anchor == cid)[0]
        if per_cluster is not None and members.size > per_cluster:
            members = rng.choice(members, per_cluster, replace=False)
        parts.append(members)
    sample_idx = np.sort(np.concatenate(parts))
    if sample_idx.size == n and np.array_equal(sample_idx, np.arange(n)):
        # per_cluster=None => every row is sampled: index views instead of a second
        # full copy of all 62 labelings (~8 GB at v2; OOM 2026-09-02). Same values.
        anchor_s = anchor
        other_labelings_s = [lab for _, lab in usable]
    else:
        anchor_s = anchor[sample_idx]
        other_labelings_s = [lab[sample_idx] for _, lab in usable]
    ident = np.arange(sample_idx.size)
    anchor_K = int(np.unique(anchor_s).size)

    # --- per-method metadata + chance-corrected AMI (audit F5) ---------------
    # Pooling raw co-association over labelings whose chance co-association ranges from
    # ~0.5 (2-cluster EOM) to ~0 (95%-noise leaf) compares quantities on different
    # scales, so the pooled 0.306 / ">=0.8 = 0" is partly baked in by method
    # composition. We (a) flag degenerate (non-comparable-granularity) labelings, (b)
    # report a chance-corrected AMI per method, and (c) report co-association PER AXIS
    # and over the COMPARABLE subset, not one blended scalar.
    meta = []
    for (r, _), lab_s in zip(usable, other_labelings_s):
        paradigm, axis = _classify_method(r["key"], anchor_rec["variant"])
        variant = r["key"].split(":")[0]
        one_directional = variant in ONE_DIRECTIONAL_VARIANTS
        n_real, singleton_frac = _granularity(lab_s)
        comparable = (anchor_K / 2.0 <= n_real <= anchor_K * 2.0) and (singleton_frac <= 0.5)
        meta.append({
            "key": r["key"], "variant": variant, "paradigm": paradigm, "axis": axis,
            "n_real_clusters": n_real, "singleton_frac": round(singleton_frac, 4),
            "comparable_granularity": bool(comparable),
            # D17/amendment #4: falsifier-only readings never enter the headline pool
            "one_directional": bool(one_directional),
            "ami_vs_anchor": float(_ami_fast(anchor_s, lab_s)),
        })
    n_comparable = sum(m["comparable_granularity"] for m in meta)
    n_degenerate = len(meta) - n_comparable
    n_onedir = sum(m["one_directional"] for m in meta)
    print(f"[s07e] {n_comparable}/{len(meta)} methods are comparable-granularity "
          f"([{anchor_K//2},{anchor_K*2}] real clusters, <=50% singletons); "
          f"{n_degenerate} degenerate (EOM mega-cluster / leaf-noise) dropped from the "
          f"comparable pool.")
    if n_onedir:
        print(f"[s07e] {n_onedir} method(s) from one-directional control backbones "
              f"{ONE_DIRECTIONAL_VARIANTS} — EXCLUDED from the headline pool, "
              f"reported on their own axis (falsifier only; D17/amendment #4).")

    # --- per-axis + comparable-subset co-association --------------------------
    def _grp(pred):
        return [ls for ls, m in zip(other_labelings_s, meta) if pred(m)]
    axis_groups = {
        # headline pool: comparable granularity AND not a one-directional control
        "comparable":            _grp(lambda m: m["comparable_granularity"]
                                      and not m["one_directional"]),
        "leiden_same_backbone":  _grp(lambda m: m["axis"].startswith("leiden_same_backbone")),
        # pooled cross-backbone = quality PEERS only (one-directional excluded);
        # each partner variant additionally gets its own axis below.
        "leiden_cross_backbone": _grp(lambda m: m["axis"].startswith("leiden_cross_backbone__")
                                      and not m["one_directional"]),
        # VERIFY-2 (a)2: paradigm pools are PEERS-ONLY too — an aim_v2 HDBSCAN or
        # softmix labeling is just as one-directional as its Leiden run.
        "density":               _grp(lambda m: m["paradigm"] == "density"
                                      and not m["one_directional"]),
        "softmix":               _grp(lambda m: m["paradigm"] == "softmix"
                                      and not m["one_directional"]),
    }
    partner_axes = sorted({m["axis"] for m in meta
                           if m["axis"].startswith("leiden_cross_backbone__")})
    for ax in partner_axes:
        axis_groups[ax] = _grp(lambda m, _ax=ax: m["axis"] == _ax)
    consensus_overall = _coassoc_streamed(other_labelings_s, anchor_s)
    consensus_by_axis = {g: _subset_consensus(ls, anchor_s, ident) for g, ls in axis_groups.items()}
    # VERIFY-2 (a)3: the fallback must also be PEERS-ONLY — falling back to the
    # all-methods pool would let one-directional AIM (and degenerate labelings)
    # silently become the headline consensus_co_association that s14 consumes.
    peer_labelings = _grp(lambda m: not m["one_directional"])
    consensus_overall_peers = (_subset_consensus(peer_labelings, anchor_s, ident)
                               if peer_labelings else None)
    # back-compat primary column = the COMPARABLE consensus; fallback chain is
    # comparable -> peers-overall -> (loud) all-methods.
    primary = consensus_by_axis["comparable"] or consensus_overall_peers
    if not primary:
        print("[s07e] WARNING: ZERO peer methods available — headline "
              "consensus_co_association falls back to the ALL-methods pool "
              "(includes one-directional controls + degenerate labelings). "
              "Interpret as diagnostic only.")
        primary = consensus_overall

    # Per-method best-match Jaccard + bidirectional stability, on a CAPPED sample
    # (jaccard_cap per anchor cluster) — co-association above stays full-membership.
    if jaccard_cap is not None and (per_cluster is None or per_cluster > jaccard_cap):
        rng_j = np.random.default_rng(seed + 1)
        parts_j = []
        for cid in np.unique(anchor):
            members = np.nonzero(anchor == cid)[0]
            if members.size > jaccard_cap:
                members = rng_j.choice(members, jaccard_cap, replace=False)
            parts_j.append(members)
        jac_idx = np.sort(np.concatenate(parts_j))
        anchor_j = anchor[jac_idx]
        jac_labelings = [lab[jac_idx] for _, lab in usable]
        print(f"[s07e] jaccard/bidirectional loop capped at {jaccard_cap}/cluster "
              f"({jac_idx.size:,} rows; co-association stays full-membership)")
    else:
        anchor_j = anchor_s
        jac_labelings = other_labelings_s
    per_method_jac = {}
    per_method_bidir = {}
    for (r, _), lab_j in zip(usable, jac_labelings):
        per_method_jac[r["key"]] = rigor.best_match_jaccard(anchor_j, lab_j)
        bd = rigor.bidirectional_stability(anchor_j, lab_j)
        per_method_bidir[r["key"]] = {c: v["stability"] for c, v in bd.items()}

    def _g(d, cid):
        v = d.get(cid)
        return float(v) if v is not None else float("nan")

    # VERIFY-2 (a)2: pooled jaccard/bidir aggregates are PEERS-ONLY (per-method
    # values for one-directional controls remain in the sidecar/methods list).
    _onedir_keys = {m["key"] for m in meta if m["one_directional"]}
    rows = []
    for cid in np.unique(anchor):
        jacs = [per_method_jac[k].get(cid, 0.0) for k in per_method_jac
                if k not in _onedir_keys]
        bidirs = [per_method_bidir[k].get(cid, 0.0) for k in per_method_bidir
                  if k not in _onedir_keys]
        row = {
            "anchor_cluster_id": int(cid),
            "anchor_size": int(np.count_nonzero(anchor == cid)),
            "n_methods_compared": len(usable),
            "fragment_floor_min_size": fragment_floor["cluster_min_size"],
            "fragment_rows_excluded": fragment_floor["n_rows_excluded"],
            "n_methods_comparable": n_comparable,
            "n_methods_one_directional": n_onedir,
            # F5: primary consensus is now the chance-comparable subset (not the
            # degenerate-polluted pool). per-axis columns let you see WHERE agreement is.
            "consensus_co_association": _g(primary, cid),
            "consensus_comparable": _g(consensus_by_axis["comparable"], cid),
            "consensus_overall_all_methods": _g(consensus_overall, cid),
            "consensus_leiden_same_backbone": _g(consensus_by_axis["leiden_same_backbone"], cid),
            "consensus_leiden_cross_backbone": _g(consensus_by_axis["leiden_cross_backbone"], cid),
            "consensus_density": _g(consensus_by_axis["density"], cid),
            "consensus_softmix": _g(consensus_by_axis["softmix"], cid),
            "mean_best_jaccard": float(np.mean(jacs)) if jacs else 0.0,
            "min_best_jaccard": float(np.min(jacs)) if jacs else 0.0,
            "mean_bidirectional_stability": float(np.mean(bidirs)) if bidirs else 0.0,
        }
        # per-partner cross-backbone axes (one-directional partners appear ONLY
        # here — falsifier reading, never in the pooled/headline columns)
        for ax in partner_axes:
            row[f"consensus_{ax}"] = _g(consensus_by_axis[ax], cid)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("consensus_co_association", ascending=False)
    df["anchor_key"] = anchor_key
    df["methods"] = ", ".join(k for k in per_method_jac)

    out = config.cross_method_consensus_path()
    df.to_parquet(out, index=False)
    # per-method metadata sidecar (axis, granularity, comparability, chance-corrected AMI)
    meta_out = out.replace(".parquet", "_methods.parquet")
    meta_df = pd.DataFrame(meta)
    meta_df.to_parquet(meta_out, index=False)

    print(f"[s07e] wrote {out}")
    print(f"[s07e] wrote per-method metadata (axis/granularity/AMI) -> {meta_out}")
    # chance-corrected AMI per axis (the headline cross-method number that IS
    # comparable). Cross-backbone axes are PER PARTNER — never pooled across
    # partner variants (AIM contamination guard); one-directional partners are
    # annotated so their AMI is read as falsifier-only.
    for ax in (["leiden_same_backbone_native", "leiden_same_backbone_dr"]
               + partner_axes + ["density", "softmix"]):
        ms = [m for m in meta if m["axis"] == ax]
        if ms:
            onedir = all(m["one_directional"] for m in ms)
            print(f"[s07e]   AMI(anchor={anchor_rec['variant']}/{anchor_tag}, {ax}): "
                  f"mean={np.mean([m['ami_vs_anchor'] for m in ms]):.3f} "
                  f"(n={len(ms)})"
                  + (" [ONE-DIRECTIONAL control — falsifier only, never positive "
                     "confirmation]" if onedir else ""))
    comp = df["consensus_comparable"].dropna()
    print(f"[s07e] COMPARABLE consensus: mean={comp.mean():.3f} | "
          f">=0.5: {(comp >= 0.5).sum()} | >=0.8: {(comp >= 0.8).sum()}  "
          f"(overall-all-methods mean={df['consensus_overall_all_methods'].mean():.3f} — "
          f"degenerate-polluted, do NOT headline)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-variant", default=None)
    ap.add_argument("--anchor-tag", default=None, help="e.g. pca512, pacmap128")
    ap.add_argument("--per-cluster", type=int, default=None,
                    help="cap members per anchor cluster (default: ALL — co-association "
                         "is O(m) per labeling, so no subsampling is needed)")
    ap.add_argument("--include-seeds", action="store_true",
                    help="also include all seeds at the reference config as methods")
    ap.add_argument("--no-paradigms", action="store_true",
                    help="exclude the HDBSCAN/soft-mixture paradigms (Leiden x DR x seed only)")
    ap.add_argument("--jaccard-cap", type=int, default=2000,
                    help="cap members per anchor cluster for the best-match-Jaccard/"
                         "bidirectional loop only (default 2000; 0 = uncapped — "
                         "co-association is always full-membership)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(anchor_variant=args.anchor_variant, anchor_tag=args.anchor_tag,
        per_cluster=args.per_cluster, include_seeds=args.include_seeds,
        include_paradigms=not args.no_paradigms, seed=args.seed,
        jaccard_cap=(args.jaccard_cap if args.jaccard_cap > 0 else None))

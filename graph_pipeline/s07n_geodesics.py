"""
Step 07n: Geodesic Structure of the Embedding Manifold  (standalone)
=====================================================================
THE QUESTION. Ambient (straight-line) distance on the embedding sphere ignores
the manifold: two frames can sit close in ambient space while every path along
the data connects them only through a long detour (a FOLD — two sheets of the
manifold pressed together), or far apart yet connected almost isometrically.
This step measures the manifold's GEODESIC structure on the existing s04 kNN
graph — full-data graph, never all-pairs — and asks (a) how far graph geodesics
depart from ambient distances (global distortion), (b) WHERE the manifold folds
(ranked landmark-pair lists with example point ids), and (c) whether two
backbones agree on the geodesic (metric-intrinsic) structure, the geodesic
complement to s07l's second-order geometry concordance.

DESIGN (landmark-based — the "no dense all-pairs / N x N" contract):
  landmarks  : farthest-point sampling (FPS) over a uniform candidate pool of
               rows; robust variant (pick at the --fps-quantile of the current
               min-distance, default 0.98, not the max) so the extreme hull —
               where capture artifacts concentrate (QC lesson) — is skipped.
  geodesics  : batched multi-source Dijkstra (scipy.sparse.csgraph) over the
               s04 kNN graph with edge weights = ambient euclidean-on-sphere
               distances (d = sqrt(2-2*sim), the s09 conversion; s04 stores
               FAISS inner-product similarities). Persists ONLY the L x L
               landmark matrix + P probe-landmark-to-all rows — never the
               full L x N matrix. Resumable per batch; the progress ledger is
               keyed to a sha256 of the landmark row set + the kNN-input
               fingerprint + all shape params, and the ledger is deleted
               together with the partial once the final matrix lands.
  distortion : geodesic/ambient ratio over landmark pairs (distribution,
               scatter stats, per-landmark means, ambient-decile curve) +
               FOLD detection (low ambient AND high geodesic at configurable
               quantile bounds AND ratio >= --fold-min-ratio) + the reverse
               ("wormholes": high ambient, geodesic in the low tail). Renders
               a verdict (folded / near-isometric / intermediate).
  pointfield : per-point mean geodesic/ambient distortion over the P probe
               landmarks — an exportable spatial field (parquet with LV95
               coords), the geodesic sibling of the s15/s16 fields.
  concord    : CROSS-MODEL mode (--variant-a/--tag-a/--variant-b/--tag-b, the
               s07l pairwise-generic design): Spearman of the shared
               landmark-pair geodesic matrices, landmarks translated through
               the verified cross-variant alignment parquet (confident rows
               only), vs a landmark-permutation null; self-pairs (same
               variant, two tags) are the within-model ceilings.

MATHEMATICAL NOTE. Every kNN edge weight IS the ambient distance between its
endpoints, so graph geodesic >= ambient always (triangle inequality); the
distortion ratio is >= 1 up to float error. "Folds" are ratio >> 1 at small
ambient; "wormholes" are long-ambient pairs whose geodesic sits in the LOW
geodesic tail (unexpectedly direct routes), not ratio < 1.

CERTIFICATION (synthetic_validation.py pattern). `certify` runs a known-answer
battery on synthetic manifolds generated in-script through the SAME core
functions the real stages call: a swiss-roll (graph geodesics must recover the
analytic unrolled distances; cross-sheet pairs must be flagged as folds), a
flat gaussian blob (distortion ~1, zero folds, near-isometric verdict), two
blobs bridged by a thin detour neck (cross-blob pairs flagged), and a
concordance pair (same manifold under two rotations -> Spearman ~ ceiling;
unrelated data -> null; plus a checkpoint/lifecycle/gate gauntlet certifying
the resume guards, the upfront edge ceiling, the k-file scan and the
threshold gate). 0 FAIL at full scale writes GEODESIC_BATTERY_CERTIFIED.marker,
which BINDS the exact fold/verdict constants; the verdict-carrying stages
(`distortion`, `concord`) REFUSE on real data until that marker exists AND
matches the current constants (LANDSCAPE_VARIANT=synthetic is exempt — that is
how the battery itself runs). A `distortion` run with ANY CLI-overridden
fold/wormhole threshold emits an 'uncertified-thresholds:'-prefixed verdict
with no certified_marker stamp — the battery certifies only the defaults.
`--selftest` is the same battery at tiny scale (n<=3000, CPU, no marker, no
real artifacts touched).

NOT wired into run_pipeline.STEPS — run explicitly:
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python s07n_geodesics.py all
    python s07n_geodesics.py concord --variant-a 7b --tag-a native4096 \
        --variant-b vjepa2 --tag-b native1664
    # within-model ceiling:
    python s07n_geodesics.py concord --variant-a 7b --tag-a native4096 \
        --variant-b 7b --tag-b pca256
    python s07n_geodesics.py certify          # full-scale battery -> marker
    python s07n_geodesics.py --selftest       # tiny battery, CPU, no marker

Outputs under {outputs*}/geodesics/<tag>/ :
    landmarks.parquet (+ landmarks_meta.json)
    geo_landmark_matrix.npy (+ geo_matrix_meta.json, geo_probe_rows.npy)
    pair_distortion.parquet, distortion_summary.json,
    fold_pairs.parquet, wormhole_pairs.parquet,
    point_distortion_field.parquet (+ .npy), report.md,
    concord_{A}_vs_{B}.json/.md (+ per-side matrices/landmarks)
CPU-only by design (scipy Dijkstra; runs safely next to GPU lanes). The
full-scale Dijkstra sweep is hours-long — it is batch-checkpointed and
resumable throughout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import rigor   # noqa: E402  (empirical_pvalue for the concordance null)

CERT_MARKER = os.path.join(config.BASE_DIR, "GEODESIC_BATTERY_CERTIFIED.marker")
DEFAULT_ALIGNMENT = os.path.join(
    config.BASE_DIR, "outputs", "cross_variant_alignment.parquet")

# scipy csgraph is int32-indexed; nnz >= 2^31 overflows and crashes ("Out of
# bounds on buffer access", the s07i 2026-06-03 failure). Refuse, never guess.
INT32_EDGE_CEILING = 2 ** 31
# s04 "distances" arrays store cosine inner products (col 0 = self ~1.0) — the
# s07l twin-mask convention; a file whose col 0 reads ~0 is a distance file and
# is refused rather than mis-converted.
SELF_SIM_MIN = 0.999

# Fold / wormhole quantile defaults (configurable via CLI; the battery
# certifies exactly these defaults).
FOLD_AMB_Q = 0.50          # ambient must be <= this quantile of finite pair ambients
FOLD_GEO_Q = 0.75          # geodesic must be >= this quantile of finite pair geodesics
FOLD_MIN_RATIO = 2.0       # and the detour ratio must be at least this
WORM_AMB_Q = 0.75          # wormholes: ambient >= this quantile ...
WORM_GEO_Q = 0.25          # ... while geodesic <= this quantile

# Verdict rule v1 (battery-certified; s07g G6 pattern — the rule is a documented
# constant, recorded verbatim in every summary):
VERDICT_FOLD_FRAC_MIN = 0.002   # flagged fold-pair fraction that reads "folded"
VERDICT_ISO_P95_MAX = 1.6       # p95 detour ratio that still reads "near-isometric"
VERDICT_RULE = (
    "v1.1: 'folded' if fold_pair_fraction >= 0.002; 'near-isometric' if p95 "
    "geodesic/ambient ratio <= 1.6 AND fold_pair_fraction < 0.0005; else "
    "'intermediate'. Fold flag = ambient <= Q(amb_q) AND geodesic >= Q(geo_q) "
    "AND ratio >= min_ratio over finite landmark pairs (kept landmarks only). "
    "All pair fractions/quantiles live in FPS-LANDMARK-pair space (FPS is "
    "volume-weighted over the manifold's extent and over-represents the "
    "sparse periphery) — NOT corpus-image-mass-weighted; the battery "
    "certifies this same space, and the verdict is certified ONLY at the "
    "default thresholds.")

# Landmarks whose Dijkstra reaches under this fraction of nodes sit on a
# disconnected speck (near-duplicate islands, s07i) — excluded from every pair
# statistic and from probe duty, reported in the matrix meta.
REACH_MIN_FRAC = 0.5

# One-directional control backbones (D17 / PREREG_AMENDMENTS #4) — s07l rule.
ONE_DIRECTIONAL_VARIANTS = ("aim_v2",)


# ---------------------------------------------------------------------------
# certified-constant / checkpoint-key helpers
# ---------------------------------------------------------------------------
def _certified_defaults():
    """The exact fold/wormhole thresholds the battery certifies. A verdict
    computed under ANY CLI-overridden threshold is NOT certified (2026-07-31
    review finding 3) — the gate compares against this single source."""
    return {"fold_amb_q": FOLD_AMB_Q, "fold_geo_q": FOLD_GEO_Q,
            "fold_min_ratio": FOLD_MIN_RATIO, "worm_amb_q": WORM_AMB_Q,
            "worm_geo_q": WORM_GEO_Q}


def _verdict_constants():
    return {"fold_frac_min": VERDICT_FOLD_FRAC_MIN,
            "iso_p95_max": VERDICT_ISO_P95_MAX}


def _threshold_overrides(fold_amb_q, fold_geo_q, fold_min_ratio,
                         worm_amb_q, worm_geo_q):
    """{name: {'certified': default, 'used': value}} for every fold/wormhole
    threshold differing from the battery-certified defaults; {} == certified
    configuration."""
    used = {"fold_amb_q": fold_amb_q, "fold_geo_q": fold_geo_q,
            "fold_min_ratio": fold_min_ratio, "worm_amb_q": worm_amb_q,
            "worm_geo_q": worm_geo_q}
    cert = _certified_defaults()
    return {k: {"certified": cert[k], "used": used[k]}
            for k in cert if used[k] != cert[k]}


def _marker_defaults_current(marker):
    """True iff the certification marker was written for the CURRENT verdict
    rule + threshold constants — editing any constant invalidates the marker
    until the battery is re-run."""
    return (marker.get("fold_defaults") == _certified_defaults()
            and marker.get("verdict_constants") == _verdict_constants()
            and marker.get("verdict_rule") == VERDICT_RULE)


def _hash_rows(rows):
    """sha256 content hash of a landmark row-index array — the checkpoint key
    that binds every Dijkstra ledger / cached matrix to the EXACT landmark set
    (order included: matrix row order IS the FPS pick order)."""
    a = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def _atomic_save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# certification gate
# ---------------------------------------------------------------------------
def _require_certified(what):
    """Verdict-carrying stages refuse on real data until the battery marker
    exists AND was written for the CURRENT verdict-rule/threshold constants
    (synthetic_validation.py pattern). The synthetic variant is exempt —
    the battery itself runs there."""
    if config.VARIANT == "synthetic":
        return
    if not os.path.exists(CERT_MARKER):
        sys.exit(
            f"[s07n] {what} renders a VERDICT but the instrument is UNCERTIFIED "
            f"({os.path.basename(CERT_MARKER)} missing). Run\n"
            f"    conda run -n baukultur_vpr python s07n_geodesics.py certify\n"
            f"first; verdicts on real data are only admissible after the "
            f"known-answer battery passes at full scale.")
    try:
        with open(CERT_MARKER) as f:
            marker = json.load(f)
    except (OSError, json.JSONDecodeError):
        sys.exit(f"[s07n] {CERT_MARKER} is unreadable/corrupt — re-run "
                 f"'s07n_geodesics.py certify' to re-certify.")
    if not _marker_defaults_current(marker):
        sys.exit(
            f"[s07n] {what}: the certification marker was written for "
            f"DIFFERENT verdict-rule / threshold constants than this code "
            f"(the rule text or a FOLD_*/WORM_*/VERDICT_* constant changed "
            f"since certification). Re-run 's07n_geodesics.py certify' — "
            f"verdicts are only admissible under battery-certified constants.")


# ---------------------------------------------------------------------------
# variant / alignment / data loading (s07l design language)
# ---------------------------------------------------------------------------
def _variant_dir(variant):
    if variant == config.VARIANT:
        return config.OUTPUT_DIR
    d = config.all_variant_output_dirs().get(variant)
    if d is None and variant in config._VARIANT_CONFIG:
        # declared but not a cross-backbone peer (the isolated-signal arms, 2026-09-24): resolve by its own out_subdir
        cand = os.path.join(config.BASE_DIR, config._VARIANT_CONFIG[variant]["out_subdir"])
        d = cand if os.path.isdir(cand) else None
    if d is None:
        sys.exit(f"[s07n] variant {variant!r} has no output dir on disk")
    return d


def _geo_dir(variant, tag):
    # GEODESICS_OUT_SUBDIR: isolate arms that share a tag but differ in --k —
    # without it a second arm sees the first arm's checkpoints and silently
    # skips every stage (the 2026-08-12 k=100 no-op).
    sub = os.environ.get("GEODESICS_OUT_SUBDIR", tag)
    d = os.path.join(_variant_dir(variant), "geodesics", sub)
    os.makedirs(d, exist_ok=True)
    return d


def _manifest_iids(variant):
    return pd.read_parquet(os.path.join(_variant_dir(variant), "manifest.parquet"),
                           columns=["image_id"])["image_id"].to_numpy()


def _id_column(variant):
    # the v1 rowmap hub IS vith16plus (s07l convention)
    return "image_id_vith16plus" if variant == "vith16plus" else f"image_id_{variant}"


def aligned_row_indices(variant_a, variant_b, alignment_path):
    """(idx_a, idx_b) positional row indices of confidently-aligned images.
    Self-pair = identity over all rows (the within-model ceiling; no map)."""
    iids_a = _manifest_iids(variant_a)
    if variant_a == variant_b:
        n = len(iids_a)
        return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)
    if not os.path.exists(alignment_path):
        sys.exit(f"[s07n] cross-variant pair needs the row map; missing: "
                 f"{alignment_path}\nrun scripts/one_off/build_cross_variant_rowmap.py")
    amap = pd.read_parquet(alignment_path)
    ca, cb = _id_column(variant_a), _id_column(variant_b)
    for c in (ca, cb):
        if c not in amap.columns:
            sys.exit(f"[s07n] alignment map lacks column {c} — extend the map first")
    sub = amap.loc[amap["confident"] & amap[ca].notna() & amap[cb].notna(), [ca, cb]]
    iids_b = _manifest_iids(variant_b)
    pos_a = pd.Series(np.arange(len(iids_a), dtype=np.int64), index=iids_a)
    pos_b = pd.Series(np.arange(len(iids_b), dtype=np.int64), index=iids_b)
    ia = pos_a.reindex(sub[ca].to_numpy()).to_numpy()
    ib = pos_b.reindex(sub[cb].to_numpy()).to_numpy()
    ok = ~(pd.isna(ia) | pd.isna(ib))
    ia = ia[ok].astype(np.int64)
    ib = ib[ok].astype(np.int64)
    print(f"[s07n] aligned rows: {len(ia):,} confident "
          f"(manifests {len(iids_a):,}/{len(iids_b):,})")
    return ia, ib


def _load_rows(variant, tag, rows):
    """Gather rows (float32, re-unit-normed) from a tag's memmap. Paths built
    manually — config's helpers are bound to the ACTIVE variant (s07l)."""
    d = _variant_dir(variant)
    if tag.startswith("pca"):
        mpath = os.path.join(d, f"pca_{int(tag[3:])}.mmap")
        spath = os.path.join(d, f"pca_{int(tag[3:])}_shape.json")
    elif tag.startswith("native"):
        mpath = os.path.join(d, "embeddings_normed.mmap")
        spath = os.path.join(d, "embeddings_normed_shape.json")
    else:
        mpath = os.path.join(d, f"reduced_{tag}.mmap")
        spath = os.path.join(d, f"reduced_{tag}_shape.json")
    if not os.path.exists(mpath) or not os.path.exists(spath):
        sys.exit(f"[s07n] embedding memmap for {variant}:{tag} missing "
                 f"({mpath}) — run the upstream steps first")
    with open(spath) as f:
        meta = json.load(f)
    mm = np.memmap(mpath, dtype=meta.get("dtype", "float32"), mode="r",
                   shape=tuple(meta["shape"]))
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows)                      # sequential-ish IO
    out = np.empty((len(rows), mm.shape[1]), dtype=np.float32)
    out[order] = mm[rows[order]].astype(np.float32)
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    return out / nrm


def _n_rows(variant, tag):
    d = _variant_dir(variant)
    if tag.startswith("pca"):
        spath = os.path.join(d, f"pca_{int(tag[3:])}_shape.json")
    elif tag.startswith("native"):
        spath = os.path.join(d, "embeddings_normed_shape.json")
    else:
        spath = os.path.join(d, f"reduced_{tag}_shape.json")
    if not os.path.exists(spath):
        sys.exit(f"[s07n] shape sidecar missing for {variant}:{tag} ({spath})")
    with open(spath) as f:
        return int(json.load(f)["shape"][0])


def _knn_paths(variant, tag, k):
    d = _variant_dir(variant)
    return (os.path.join(d, f"neighbors_k{k}_{tag}.npy"),
            os.path.join(d, f"distances_k{k}_{tag}.npy"))


def _best_k_in_dir(d, tag):
    """(k_file, k_use) of the best USABLE s04 kNN pair in output dir ``d`` —
    only file PAIRS that actually exist are eligible (an orphan half, e.g.
    distances_k200 without its neighbors twin, is skipped; the old scan could
    return a k whose artifacts did not exist and crash later in the
    fingerprint stat — 2026-07-31 review finding 5). k_use caps at 100 (the
    proven int32/VRAM profile — the symmetric k=200 graph exceeds the int32
    edge ceiling at 7.2M rows; s07i convention). Preference: the largest
    exact-fit k <= 100; else the smallest oversize pair, prefix-sliced to 100
    columns (s04 columns are sorted by descending similarity, so the prefix
    IS the exact 100-NN list — battery-checked: knn_prefix_slice_equiv)."""
    avail = []
    for k in sorted(set(config.KNN_K_VALUES) | {config.REF_K}, reverse=True):
        pn = os.path.join(d, f"neighbors_k{k}_{tag}.npy")
        pdist = os.path.join(d, f"distances_k{k}_{tag}.npy")
        if os.path.exists(pn) and os.path.exists(pdist):
            avail.append(k)
    if not avail:
        return None
    fit = [k for k in avail if k <= 100]
    if fit:
        return max(fit), max(fit)
    k = min(avail)
    return k, 100


def _best_k(variant, tag):
    return _best_k_in_dir(_variant_dir(variant), tag)


# ---------------------------------------------------------------------------
# graph construction
# ---------------------------------------------------------------------------
def _graph_from_knn_dist(nbr, dist, n):
    """Symmetric CSR distance graph from (n, k) neighbor ids + DISTANCES.
    Mirrors s09's _knn_distance_graph (drop self / invalid, symmetrize with
    elementwise max) but is variant-generic and takes distances directly so the
    battery can feed exact euclidean kNN. int32/float64 normalized once so
    Dijkstra never re-copies per batch."""
    import scipy.sparse as sp
    k = nbr.shape[1]
    # UPFRONT ceiling refusal, from the SHAPE alone, before ANY triplet/COO
    # allocation: the symmetric graph has at most 2*n*k directed edges; at v2
    # scale (~21M x k100 -> 4.2B) the old post-materialization nnz check
    # OOMed/thrashed long before it could fire (2026-07-31 review finding 4).
    ub = 2 * int(n) * int(k)
    if ub >= INT32_EDGE_CEILING:
        sys.exit(f"[s07n] symmetric kNN graph upper bound 2*n*k = {ub:,} "
                 f"edges >= 2^31 — scipy csgraph would overflow int32 (and "
                 f"the COO build would OOM first). Use a smaller k "
                 f"(k=100 fits at 7.2M rows).")
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = np.asarray(nbr, dtype=np.int32).ravel()
    w = np.asarray(dist, dtype=np.float64).ravel()
    keep = (rows != cols) & (cols >= 0)
    rows, cols, w = rows[keep], cols[keep], w[keep]
    M = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    del rows, cols, w
    M = M.maximum(M.T).tocsr()
    if M.nnz >= INT32_EDGE_CEILING:
        sys.exit(f"[s07n] symmetric kNN graph has {M.nnz:,} edges >= 2^31 — "
                 f"scipy csgraph would overflow int32. Use a smaller k "
                 f"(k=100 fits at 7.2M rows).")
    M.indices = M.indices.astype(np.int32, copy=False)
    M.indptr = M.indptr.astype(np.int32, copy=False)
    M.data = M.data.astype(np.float64, copy=False)
    return M


def _distance_graph(variant, tag, k_file, k_use=None):
    """Symmetric ambient-distance graph from the s04 artifacts. s04 stores
    cosine inner products (FAISS IP on L2-normed rows, col 0 = self) — probe
    the scale (s07l 2026-07-16 lesson) and convert d = sqrt(2-2*sim). When
    k_use < k_file the first k_use columns are used (s04 columns are sorted
    by descending similarity, so the prefix IS the exact k_use-NN list —
    battery-checked: knn_prefix_slice_equiv)."""
    k_use = int(k_file) if k_use is None else int(k_use)
    pn, pdist = _knn_paths(variant, tag, k_file)
    for p in (pn, pdist):
        if not os.path.exists(p):
            sys.exit(f"[s07n] s04 kNN artifact missing: {p} — run step 4 first")
    nbr_m = np.load(pn, mmap_mode="r")
    sim_m = np.load(pdist, mmap_mode="r")
    probe = np.asarray(sim_m[:1000, 0], dtype=np.float64)
    if float((probe >= SELF_SIM_MIN).mean()) <= 0.99:
        sys.exit(f"[s07n] column 0 of {pdist} does not read as the s04 self-"
                 f"similarity (~1.0) — this file may store distances, not "
                 f"inner products. Refusing to guess the scale.")
    n = nbr_m.shape[0]
    if k_use > nbr_m.shape[1]:
        sys.exit(f"[s07n] requested k_use={k_use} exceeds the file's "
                 f"k={nbr_m.shape[1]} ({pn})")
    print(f"[s07n] building symmetric distance graph: n={n:,} k={k_use} "
          f"(file k={sim_m.shape[1]}; {variant}:{tag})", flush=True)
    nbr = np.asarray(nbr_m)[:, :k_use]
    s = np.asarray(sim_m)[:, :k_use].astype(np.float64)
    d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * s))
    return _graph_from_knn_dist(nbr, d, n), n


# ---------------------------------------------------------------------------
# farthest-point sampling
# ---------------------------------------------------------------------------
def _fps_select(X, n_pick, seed, quantile):
    """Robust FPS over the candidate matrix X: each step picks the point AT the
    ``quantile`` of the current min-distance-to-selected (quantile=1.0 = classic
    FPS). The sub-maximal pick skips the extreme ambient hull, where capture
    artifacts concentrate (QC lesson: pole bands/hull corners). Returns
    (indices_into_X in pick order, fps radius at each pick)."""
    n = len(X)
    if n_pick >= n:
        sys.exit(f"[s07n] FPS: n_pick={n_pick} >= pool size {n}")
    rng = np.random.default_rng(seed)
    sq = np.einsum("ij,ij->i", X, X)

    def dist_to(i):
        return np.sqrt(np.maximum(0.0, sq + sq[i] - 2.0 * (X @ X[i])))

    picked = np.empty(n_pick, dtype=np.int64)
    radii = np.empty(n_pick, dtype=np.float64)
    picked[0] = int(rng.integers(n))
    radii[0] = np.nan
    mind = dist_to(picked[0])
    for i in range(1, n_pick):
        thr = float(np.quantile(mind, quantile))
        if thr <= 0.0:
            sys.exit(f"[s07n] FPS degenerate at pick {i}: the {quantile:.2f} "
                     f"quantile of min-distances is 0 (pool dominated by "
                     f"duplicates) — enlarge --pool-size or raise --fps-quantile.")
        cand = np.flatnonzero(mind >= thr)
        nxt = int(cand[np.argmin(mind[cand])])     # the point AT the quantile
        picked[i] = nxt
        radii[i] = float(mind[nxt])
        np.minimum(mind, dist_to(nxt), out=mind)
    return picked, radii


# ---------------------------------------------------------------------------
# batched multi-source Dijkstra (shared by real stages and battery)
# ---------------------------------------------------------------------------
def _dijkstra_rows(G, sources):
    from scipy.sparse.csgraph import dijkstra
    return dijkstra(G, directed=True,          # G already symmetric
                    indices=np.asarray(sources, dtype=np.int64))


def _landmark_geodesic_matrix(G, rows, batch=50, ckpt_prefix=None,
                              probe_path=None, probe_count=0, n=None,
                              input_fp=None):
    """L x L geodesic matrix (float64, min-symmetrized) + per-landmark reach
    counts, via batched multi-source Dijkstra. ONLY the L x L matrix and the
    optional probe-landmark-to-all rows are kept — never L x N.

    ``ckpt_prefix`` enables per-batch resume (partial matrix + progress json,
    atomic os.replace writes); None = in-memory (the battery path). The
    progress ledger is KEYED to everything that affects the output:
    L/n/batch/probe_count, the kNN-input fingerprint AND a sha256 of the
    landmark row array itself — resuming against a regenerated landmark set
    (same L, different rows) REFUSES instead of silently mixing row blocks
    from two landmark sets (2026-07-31 review finding 1). A ledger with
    finished batches whose partial matrix is missing refuses too — a stale
    ledger would otherwise 'resume' straight into an all-inf matrix (finding
    2). Both guards are battery-certified (ckpt_* checks). Probe rows: the
    first ``probe_count`` landmarks (in pick order) whose own Dijkstra
    reaches >= REACH_MIN_FRAC of nodes get their full distance row written to
    ``probe_path`` (float32 npy memmap, (probe_count, n)). Returns
    (geo LxL float64, reach int64 per landmark, probe_ranks list, max_asym)."""
    rows = np.asarray(rows, dtype=np.int64)
    L = len(rows)
    n = int(n if n is not None else (G.shape[0]))
    nb = (L + batch - 1) // batch
    rows_hash = _hash_rows(rows)

    prog = {"done": [], "reach": {}, "probe_ranks": [], "batch": batch,
            "L": L, "n": n, "probe_count": int(probe_count),
            "rows_hash": rows_hash, "input_fingerprint": input_fp or ""}
    mat_path = (ckpt_prefix + "_matrix_partial.npy") if ckpt_prefix else None
    prog_path = (ckpt_prefix + "_progress.json") if ckpt_prefix else None
    geo = np.full((L, L), np.inf, dtype=np.float64)
    if ckpt_prefix and os.path.exists(prog_path):
        with open(prog_path) as f:
            prog = json.load(f)
        if (prog.get("L") != L or prog.get("n") != n
                or prog.get("batch") != batch
                or prog.get("probe_count") != int(probe_count)):
            sys.exit(f"[s07n] {prog_path} was written for L={prog.get('L')} "
                     f"n={prog.get('n')} batch={prog.get('batch')} "
                     f"probe_count={prog.get('probe_count')} — current call "
                     f"is L={L} n={n} batch={batch} probe_count={probe_count}. "
                     f"Delete the checkpoint set to restart with new "
                     f"parameters.")
        if prog.get("rows_hash") != rows_hash:
            sys.exit(f"[s07n] {prog_path} was written for a DIFFERENT "
                     f"landmark set (rows sha256 "
                     f"{str(prog.get('rows_hash'))[:12]} != current "
                     f"{rows_hash[:12]}) — the landmark set was regenerated "
                     f"after this checkpoint. Resuming would silently mix "
                     f"geodesic row blocks from two landmark sets. Delete "
                     f"the checkpoint set (rm {ckpt_prefix}_*) to recompute "
                     f"against the current landmarks.")
        config.check_input_fingerprint(prog.get("input_fingerprint", ""),
                                       input_fp or "", f"s07n dijkstra {ckpt_prefix}",
                                       rebuild_hint=f"rm {ckpt_prefix}_*")
        if prog["done"] and not os.path.exists(mat_path):
            sys.exit(f"[s07n] {prog_path} records {len(prog['done'])} "
                     f"finished batches but {mat_path} is missing — a stale "
                     f"ledger without its artifact. 'Resuming' would skip "
                     f"those batches and emit an all-inf matrix. Delete "
                     f"{prog_path} to rebuild from scratch.")
        if os.path.exists(mat_path):
            geo = np.load(mat_path)

    probe_mm = None
    if probe_path and probe_count > 0:
        if os.path.exists(probe_path):
            probe_mm = np.lib.format.open_memmap(probe_path, mode="r+")
            if probe_mm.shape != (probe_count, n) or probe_mm.dtype != np.float32:
                sys.exit(f"[s07n] {probe_path} is shape {probe_mm.shape} "
                         f"{probe_mm.dtype} — expected ({probe_count}, {n}) "
                         f"float32. Stale probe artifact from different "
                         f"parameters; delete it.")
        else:
            probe_mm = np.lib.format.open_memmap(
                probe_path, mode="w+", dtype=np.float32, shape=(probe_count, n))
            probe_mm[:] = np.inf

    for b in range(nb):
        if b in prog["done"]:
            continue
        s, e = b * batch, min((b + 1) * batch, L)
        t0 = time.time()
        D = _dijkstra_rows(G, rows[s:e])
        geo[s:e, :] = D[:, rows]
        for j, rank in enumerate(range(s, e)):
            reach = int(np.isfinite(D[j]).sum())
            prog["reach"][str(rank)] = reach
            if (probe_mm is not None and len(prog["probe_ranks"]) < probe_count
                    and reach >= REACH_MIN_FRAC * n):
                probe_mm[len(prog["probe_ranks"])] = D[j].astype(np.float32)
                prog["probe_ranks"].append(rank)
        prog["done"].append(b)
        if ckpt_prefix:
            _atomic_save_npy(mat_path, geo)      # artifact BEFORE ledger
            if probe_mm is not None:
                probe_mm.flush()
            _atomic_json(prog_path, prog)
        print(f"[s07n]   dijkstra batch {b + 1}/{nb} "
              f"({e - s} sources, {time.time() - t0:.1f}s)", flush=True)

    reach = np.array([prog["reach"][str(r)] for r in range(L)], dtype=np.int64)
    # exact Dijkstra on a symmetric graph is symmetric up to float error; the
    # min-symmetrization also collapses inf/finite disagreements (impossible on
    # an undirected graph — record the asymmetry as a sanity stat upstream).
    finite_both = np.isfinite(geo) & np.isfinite(geo.T)
    max_asym = (float(np.abs(geo[finite_both] - geo.T[finite_both]).max())
                if finite_both.any() else 0.0)
    geo = np.minimum(geo, geo.T)
    np.fill_diagonal(geo, 0.0)
    return geo, reach, list(prog["probe_ranks"]), max_asym


# ---------------------------------------------------------------------------
# distortion / fold math (pure; the battery certifies these exact functions)
# ---------------------------------------------------------------------------
def _pairwise_ambient(Y):
    """Dense euclidean distances among the L landmark vectors only (L x L is
    the point of a landmark design; never applied to the corpus)."""
    sq = np.einsum("ij,ij->i", Y, Y)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Y @ Y.T)
    np.maximum(D2, 0.0, out=D2)
    D = np.sqrt(D2)
    np.fill_diagonal(D, 0.0)
    return D


def _pair_table(geo, amb, kept):
    """Upper-triangle pair table over KEPT landmark indices. Columns are
    positions into the kept-landmark list (callers translate to fps ranks)."""
    gk = geo[np.ix_(kept, kept)]
    ak = amb[np.ix_(kept, kept)]
    iu = np.triu_indices(len(kept), 1)
    g = gk[iu]
    a = ak[iu]
    finite = np.isfinite(g) & (a > 1e-12)
    ratio = np.full(len(g), np.nan)
    ratio[finite] = g[finite] / a[finite]
    return pd.DataFrame({"ka": iu[0], "kb": iu[1], "ambient": a,
                         "geodesic": g, "ratio": ratio, "finite": finite})


def _pair_summary(pairs):
    from scipy import stats
    f = pairs[pairs["finite"]]
    if len(f) < 10:
        sys.exit("[s07n] under 10 finite landmark pairs — graph shattered or "
                 "landmark set degenerate; nothing to summarize.")
    r = f["ratio"].to_numpy()
    qs = {f"ratio_p{int(q * 100):02d}": float(np.quantile(r, q))
          for q in (0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)}
    dec = []
    edges = np.quantile(f["ambient"], np.linspace(0, 1, 11))
    for d in range(10):
        hi = f["ambient"] <= edges[d + 1] if d == 9 else f["ambient"] < edges[d + 1]
        m = (f["ambient"] >= edges[d]) & hi
        dec.append({"decile": d + 1, "amb_lo": float(edges[d]),
                    "amb_hi": float(edges[d + 1]),
                    "mean_geodesic": float(f.loc[m, "geodesic"].mean()),
                    "mean_ratio": float(f.loc[m, "ratio"].mean()),
                    "n": int(m.sum())})
    return {
        "n_pairs": int(len(pairs)), "n_finite": int(len(f)),
        "frac_unreachable_pairs": float(1.0 - len(f) / max(len(pairs), 1)),
        "ambient_median": float(f["ambient"].median()),
        "geodesic_median": float(f["geodesic"].median()),
        "ratio_mean": float(r.mean()), "ratio_max": float(r.max()), **qs,
        "spearman_amb_geo": float(stats.spearmanr(f["ambient"], f["geodesic"]).statistic),
        "pearson_amb_geo": float(np.corrcoef(f["ambient"], f["geodesic"])[0, 1]),
        "ambient_decile_curve": dec,
    }


def _detect_folds(pairs, amb_q=FOLD_AMB_Q, geo_q=FOLD_GEO_Q,
                  min_ratio=FOLD_MIN_RATIO, worm_amb_q=WORM_AMB_Q,
                  worm_geo_q=WORM_GEO_Q):
    """Fold pairs: ambient <= Q(amb_q) AND geodesic >= Q(geo_q) AND ratio >=
    min_ratio (ranked by ratio desc). Wormholes (the reverse): ambient >=
    Q(worm_amb_q) AND geodesic <= Q(worm_geo_q) — unexpectedly direct
    long-range routes (ranked by ratio asc). Quantiles over finite pairs."""
    f = pairs[pairs["finite"]]
    a_lo = float(np.quantile(f["ambient"], amb_q))
    g_hi = float(np.quantile(f["geodesic"], geo_q))
    a_hi = float(np.quantile(f["ambient"], worm_amb_q))
    g_lo = float(np.quantile(f["geodesic"], worm_geo_q))
    folds = f[(f["ambient"] <= a_lo) & (f["geodesic"] >= g_hi)
              & (f["ratio"] >= min_ratio)].sort_values("ratio", ascending=False)
    worms = f[(f["ambient"] >= a_hi) & (f["geodesic"] <= g_lo)
              ].sort_values("ratio", ascending=True)
    thresholds = {"fold_amb_q": amb_q, "fold_geo_q": geo_q,
                  "fold_min_ratio": min_ratio, "worm_amb_q": worm_amb_q,
                  "worm_geo_q": worm_geo_q, "amb_le": a_lo, "geo_ge": g_hi,
                  "amb_ge": a_hi, "geo_le": g_lo}
    return folds, worms, thresholds


def _fold_verdict(n_folds, n_finite_pairs, ratio_p95):
    fold_frac = n_folds / max(n_finite_pairs, 1)
    if fold_frac >= VERDICT_FOLD_FRAC_MIN:
        v = "folded"
    elif ratio_p95 <= VERDICT_ISO_P95_MAX and fold_frac < VERDICT_FOLD_FRAC_MIN / 4:
        v = "near-isometric"
    else:
        v = "intermediate"
    return v, fold_frac


def _point_field_chunk(Xc, probe_X, geo_chunk, min_amb):
    """Per-point mean geodesic/ambient distortion over the probe landmarks for
    one chunk of points. Exact euclidean ambient (valid for unit and non-unit
    data). Probes closer than ``min_amb`` (hop-noise regime) and unreachable
    probes are excluded. Returns (mean ratio, n probes used) per point."""
    sqx = np.einsum("ij,ij->i", Xc, Xc)
    sqp = np.einsum("ij,ij->i", probe_X, probe_X)
    A2 = sqx[:, None] + sqp[None, :] - 2.0 * (Xc @ probe_X.T)
    np.maximum(A2, 0.0, out=A2)
    A = np.sqrt(A2)                                  # (chunk, P)
    Gd = geo_chunk.T.astype(np.float64)              # (chunk, P)
    valid = np.isfinite(Gd) & (A >= min_amb)
    ratio = np.where(valid, Gd / np.maximum(A, 1e-12), 0.0)
    n_used = valid.sum(axis=1)
    mean = np.where(n_used > 0, ratio.sum(axis=1) / np.maximum(n_used, 1), np.nan)
    # uint16: --probes > 255 must not silently wrap the counter
    # (2026-07-31 review finding 7c; battery-checked).
    return mean.astype(np.float32), n_used.astype(np.uint16)


# ---------------------------------------------------------------------------
# concordance core
# ---------------------------------------------------------------------------
def _concord_core(geoA, geoB, n_perm, seed):
    """Spearman of the two L x L landmark geodesic matrices over shared-finite
    upper-triangle pairs, vs a landmark-identity permutation null (rows+cols of
    B permuted together — preserves B's internal metric structure exactly)."""
    from scipy import stats
    L = geoA.shape[0]
    if geoB.shape != geoA.shape:
        sys.exit(f"[s07n] concord matrices differ in shape: "
                 f"{geoA.shape} vs {geoB.shape}")
    iu = np.triu_indices(L, 1)
    a = geoA[iu]
    b = geoB[iu]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        sys.exit("[s07n] under 10 shared-finite landmark pairs — cannot score "
                 "concordance.")
    obs = float(stats.spearmanr(a[m], b[m]).statistic)
    lp = np.log(np.maximum(a[m], 1e-12))
    lq = np.log(np.maximum(b[m], 1e-12))
    pear_log = float(np.corrcoef(lp, lq)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(L)
        bp = geoB[np.ix_(p, p)][iu]
        mm = np.isfinite(a) & np.isfinite(bp)
        null[i] = stats.spearmanr(a[mm], bp[mm]).statistic
    return {
        "spearman": obs, "pearson_log": pear_log,
        "n_pairs_scored": int(m.sum()), "frac_pairs_dropped": float(1 - m.mean()),
        "null_mean": float(null.mean()), "null_sd": float(null.std()),
        "null_p95": float(np.quantile(null, 0.95)),
        "null_p": float(rigor.empirical_pvalue(null, obs, tail="right")),
        "n_perm": int(n_perm),
    }


# ---------------------------------------------------------------------------
# stage: landmarks
# ---------------------------------------------------------------------------
def stage_landmarks(args):
    tag = args.tag or config.active_reduction_tag()
    out = _geo_dir(config.VARIANT, tag)
    lm_path = os.path.join(out, "landmarks.parquet")
    if os.path.exists(lm_path):
        print(f"[s07n] [CHECKPOINT] {lm_path} exists — skipping landmarks")
        return lm_path
    n = _n_rows(config.VARIANT, tag)
    rng = np.random.default_rng(args.seed)
    pool_size = min(args.pool_size, n)
    pool = np.sort(rng.choice(n, pool_size, replace=False))
    print(f"[s07n] loading FPS candidate pool: {pool_size:,} of {n:,} rows "
          f"({config.VARIANT}:{tag})", flush=True)
    X = _load_rows(config.VARIANT, tag, pool)
    # drop zero/non-finite rows (dead embeddings) BEFORE FPS — a zero row
    # survives _load_rows' defensive re-norm as the zero vector, which FPS
    # would treat as a maximally-distant fake landmark.
    ok = np.isfinite(X).all(axis=1) & (np.linalg.norm(X, axis=1) > 0.5)
    if not ok.all():
        X, pool = X[ok], pool[ok]
        print(f"[s07n]   dropped {int((~ok).sum())} zero/non-finite pool rows")
    t0 = time.time()
    picked, radii = _fps_select(X, args.landmarks, args.seed, args.fps_quantile)
    print(f"[s07n] FPS picked {len(picked)} landmarks in {time.time() - t0:.1f}s "
          f"(radius first->last: {radii[1]:.4f} -> {radii[-1]:.4f})")
    rows = pool[picked]
    import pyarrow.parquet as pq
    man_path = os.path.join(_variant_dir(config.VARIANT), "manifest.parquet")
    have = set(pq.read_schema(man_path).names)
    keep_cols = [c for c in ("image_id", "lv95_easting", "lv95_northing") if c in have]
    man = pd.read_parquet(man_path, columns=keep_cols)
    sub = man.iloc[rows][keep_cols].reset_index(drop=True)
    df = pd.DataFrame({"fps_rank": np.arange(len(rows)), "row": rows,
                       "fps_radius": radii})
    df = pd.concat([df, sub], axis=1)
    df.to_parquet(lm_path, index=False)
    with open(os.path.join(out, "landmarks_meta.json"), "w") as f:
        json.dump({"variant": config.VARIANT, "tag": tag, "n_rows": n,
                   "pool_size": int(pool_size), "n_landmarks": int(args.landmarks),
                   "fps_quantile": float(args.fps_quantile), "seed": int(args.seed),
                   "created": time.strftime("%F %T")}, f, indent=2)
    print(f"[s07n] wrote {lm_path}")
    return lm_path


# ---------------------------------------------------------------------------
# stage: geodesics
# ---------------------------------------------------------------------------
def stage_geodesics(args):
    tag = args.tag or config.active_reduction_tag()
    out = _geo_dir(config.VARIANT, tag)
    mat_path = os.path.join(out, "geo_landmark_matrix.npy")
    meta_path = os.path.join(out, "geo_matrix_meta.json")
    if os.path.exists(mat_path) and os.path.exists(meta_path):
        print(f"[s07n] [CHECKPOINT] {mat_path} exists — skipping geodesics")
        return
    lm_path = os.path.join(out, "landmarks.parquet")
    if not os.path.exists(lm_path):
        sys.exit(f"[s07n] {lm_path} missing — run the 'landmarks' stage first")
    lm = pd.read_parquet(lm_path)
    rows = lm["row"].to_numpy(dtype=np.int64)
    rows_hash = _hash_rows(rows)
    if args.k is not None:
        k_file = k_use = int(args.k)
    else:
        bk = _best_k(config.VARIANT, tag)
        if bk is None:
            sys.exit(f"[s07n] no s04 kNN graph for tag '{tag}' "
                     f"(variant {config.VARIANT}) — run step 4 first")
        k_file, k_use = bk
    pn, pdist = _knn_paths(config.VARIANT, tag, k_file)
    for p in (pn, pdist):
        if not os.path.exists(p):
            sys.exit(f"[s07n] s04 kNN artifact missing: {p} — run step 4 first")
    # fingerprint the kNN files AND the derived graph width (k_use): the same
    # k=200 file pair sliced to 100 vs used whole are different graphs.
    fp = config.pt_set_fingerprint([pn, pdist]) + f"|k_use={k_use}"
    G, n = _distance_graph(config.VARIANT, tag, k_file, k_use)
    probe_path = os.path.join(out, "geo_probe_rows.npy")
    geo, reach, probe_ranks, max_asym = _landmark_geodesic_matrix(
        G, rows, batch=args.batch,
        ckpt_prefix=os.path.join(out, "dijkstra"),
        probe_path=probe_path, probe_count=args.probes, n=n, input_fp=fp)
    kept = np.flatnonzero(reach >= REACH_MIN_FRAC * n)
    _atomic_save_npy(mat_path, geo.astype(np.float32))
    meta = {"variant": config.VARIANT, "tag": tag, "k": int(k_use),
            "k_file": int(k_file), "n": int(n),
            "n_landmarks": int(len(rows)), "batch": int(args.batch),
            "landmarks_hash": rows_hash,
            "n_kept": int(len(kept)),
            "kept_fps_ranks": kept.tolist(),
            "off_component_fps_ranks": np.setdiff1d(
                np.arange(len(rows)), kept).tolist(),
            "reach": reach.tolist(), "reach_min_frac": REACH_MIN_FRAC,
            "probe_fps_ranks": probe_ranks, "max_asymmetry": max_asym,
            "input_fingerprint": fp, "created": time.strftime("%F %T")}
    _atomic_json(meta_path, meta)
    # The ledger dies WITH the final write (2026-07-31 review finding 2): a
    # surviving all-done progress json would turn the documented rebuild move
    # (delete matrix+meta, re-run) into a batch-skipping all-inf matrix. The
    # bulky per-batch partial goes with it.
    for stale in (os.path.join(out, "dijkstra_progress.json"),
                  os.path.join(out, "dijkstra_matrix_partial.npy")):
        if os.path.exists(stale):
            os.remove(stale)
    print(f"[s07n] wrote {mat_path} ({len(rows)} landmarks, {len(kept)} on the "
          f"giant component, max asym {max_asym:.2e})")


# ---------------------------------------------------------------------------
# stage: distortion (VERDICT — certification-gated)
# ---------------------------------------------------------------------------
def stage_distortion(args):
    _require_certified("distortion/fold detection")
    tag = args.tag or config.active_reduction_tag()
    out = _geo_dir(config.VARIANT, tag)
    sum_path = os.path.join(out, "distortion_summary.json")
    if os.path.exists(sum_path):
        print(f"[s07n] [CHECKPOINT] {sum_path} exists — skipping distortion")
        return
    mat_path = os.path.join(out, "geo_landmark_matrix.npy")
    meta_path = os.path.join(out, "geo_matrix_meta.json")
    lm_path = os.path.join(out, "landmarks.parquet")
    for p in (mat_path, meta_path, lm_path):
        if not os.path.exists(p):
            sys.exit(f"[s07n] {p} missing — run the 'geodesics' stage first")
    geo = np.load(mat_path).astype(np.float64)
    with open(meta_path) as f:
        meta = json.load(f)
    lm = pd.read_parquet(lm_path)
    lm_hash = _hash_rows(lm["row"].to_numpy(dtype=np.int64))
    if meta.get("landmarks_hash") != lm_hash:
        sys.exit(f"[s07n] landmarks.parquet does not match "
                 f"geo_landmark_matrix.npy (landmark-set sha256 "
                 f"{lm_hash[:12]} vs matrix meta "
                 f"{str(meta.get('landmarks_hash'))[:12]}) — the landmark "
                 f"set was regenerated after the matrix was computed. Delete "
                 f"the geodesics artifacts and re-run that stage.")
    kept = np.asarray(meta["kept_fps_ranks"], dtype=np.int64)
    Y = _load_rows(config.VARIANT, tag, lm["row"].to_numpy(dtype=np.int64))
    amb = _pairwise_ambient(Y)
    pairs = _pair_table(geo, amb, kept)
    summary = _pair_summary(pairs)
    # The battery certifies EXACTLY the default thresholds (2026-07-31 review
    # finding 3): a verdict computed under any CLI-overridden fold/wormhole
    # threshold is stamped 'uncertified-thresholds:' and loses the
    # certified_marker field — it can never be quoted as certified.
    overrides = _threshold_overrides(args.fold_amb_q, args.fold_geo_q,
                                     args.fold_min_ratio, args.worm_amb_q,
                                     args.worm_geo_q)
    folds, worms, thresholds = _detect_folds(
        pairs, amb_q=args.fold_amb_q, geo_q=args.fold_geo_q,
        min_ratio=args.fold_min_ratio, worm_amb_q=args.worm_amb_q,
        worm_geo_q=args.worm_geo_q)
    verdict, fold_frac = _fold_verdict(len(folds), summary["n_finite"],
                                       summary["ratio_p95"])
    if overrides:
        print(f"[s07n] WARNING: fold/wormhole thresholds are CLI-overridden "
              f"({', '.join(sorted(overrides))}) — the battery certifies "
              f"ONLY the defaults; this verdict is exploratory, NOT "
              f"certified.")
        verdict = f"uncertified-thresholds:{verdict}"

    def _annotate(df):
        d = df.copy()
        for side in ("a", "b"):
            ranks = kept[d[f"k{side}"].to_numpy()]
            d[f"fps_rank_{side}"] = ranks
            d[f"row_{side}"] = lm["row"].to_numpy()[ranks]
            if "image_id" in lm.columns:
                d[f"image_id_{side}"] = lm["image_id"].to_numpy()[ranks]
            if "lv95_easting" in lm.columns:
                d[f"lv95_e_{side}"] = lm["lv95_easting"].to_numpy()[ranks]
                d[f"lv95_n_{side}"] = lm["lv95_northing"].to_numpy()[ranks]
        return d.drop(columns=["ka", "kb", "finite"])

    _annotate(pairs[pairs["finite"]]).to_parquet(
        os.path.join(out, "pair_distortion.parquet"), index=False)
    _annotate(folds).to_parquet(os.path.join(out, "fold_pairs.parquet"), index=False)
    _annotate(worms).to_parquet(os.path.join(out, "wormhole_pairs.parquet"), index=False)

    summary |= {
        "variant": config.VARIANT, "tag": tag, "k": meta["k"],
        "n_landmarks": meta["n_landmarks"], "n_kept": int(len(kept)),
        "landmarks_hash": lm_hash,
        "fold_thresholds": thresholds,
        "threshold_overrides": overrides,
        "pair_weighting": ("FPS-landmark pairs (volume-weighted over the "
                           "manifold's extent; over-represents the sparse "
                           "periphery — NOT corpus-image-mass-weighted)"),
        "n_fold_pairs": int(len(folds)), "n_wormhole_pairs": int(len(worms)),
        "fold_pair_fraction": float(fold_frac),
        "verdict": verdict, "verdict_rule": VERDICT_RULE,
        "certified_marker": (None if overrides
                             else os.path.basename(CERT_MARKER)),
        "created": time.strftime("%F %T"),
    }
    _atomic_json(sum_path, summary)
    print(f"[s07n] distortion: median ratio {summary['ratio_p50']:.3f}, "
          f"p95 {summary['ratio_p95']:.3f}, folds {len(folds)} "
          f"({fold_frac:.4%} of pairs) -> VERDICT: {verdict}")
    print(f"[s07n] wrote {sum_path}")


# ---------------------------------------------------------------------------
# stage: pointfield
# ---------------------------------------------------------------------------
def stage_pointfield(args):
    tag = args.tag or config.active_reduction_tag()
    out = _geo_dir(config.VARIANT, tag)
    pq_path = os.path.join(out, "point_distortion_field.parquet")
    if os.path.exists(pq_path):
        print(f"[s07n] [CHECKPOINT] {pq_path} exists — skipping pointfield")
        return
    meta_path = os.path.join(out, "geo_matrix_meta.json")
    probe_path = os.path.join(out, "geo_probe_rows.npy")
    lm_path = os.path.join(out, "landmarks.parquet")
    for p in (meta_path, probe_path, lm_path):
        if not os.path.exists(p):
            sys.exit(f"[s07n] {p} missing — run the 'geodesics' stage first")
    with open(meta_path) as f:
        meta = json.load(f)
    probe_ranks = np.asarray(meta["probe_fps_ranks"], dtype=np.int64)
    if len(probe_ranks) == 0:
        sys.exit("[s07n] no probe landmarks were assigned (all landmarks off the "
                 "giant component?) — inspect geo_matrix_meta.json")
    lm = pd.read_parquet(lm_path)
    lm_hash = _hash_rows(lm["row"].to_numpy(dtype=np.int64))
    if meta.get("landmarks_hash") != lm_hash:
        sys.exit(f"[s07n] landmarks.parquet does not match the geodesics "
                 f"artifacts (landmark-set sha256 {lm_hash[:12]} vs matrix "
                 f"meta {str(meta.get('landmarks_hash'))[:12]}) — the "
                 f"landmark set was regenerated after the probe rows were "
                 f"computed. Delete the geodesics artifacts and re-run.")
    probe_rows = lm["row"].to_numpy()[probe_ranks]
    probe_X = _load_rows(config.VARIANT, tag, probe_rows)
    geo_probe = np.lib.format.open_memmap(probe_path, mode="r")[:len(probe_ranks)]
    n = meta["n"]

    if args.field_min_amb is not None:
        min_amb = float(args.field_min_amb)
    else:
        # data-adaptive default: 10% of the median landmark-pair ambient —
        # below that, hop discretization dominates the ratio.
        amb = _pairwise_ambient(probe_X)
        min_amb = 0.1 * float(np.median(amb[np.triu_indices(len(probe_X), 1)]))
    print(f"[s07n] pointfield over {n:,} points, {len(probe_ranks)} probes, "
          f"min_amb={min_amb:.4f}")

    field_path = os.path.join(out, "point_distortion_field.npy")
    used_path = os.path.join(out, "point_distortion_nprobes.npy")
    prog_path = os.path.join(out, "pointfield_progress.json")
    chunk = args.field_chunk
    nb = (n + chunk - 1) // chunk
    prog = {"done": [], "chunk": chunk, "n": n, "min_amb": min_amb,
            "landmarks_hash": lm_hash, "n_probes": int(len(probe_ranks))}
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            prog = json.load(f)
        if (prog.get("chunk") != chunk or prog.get("n") != n
                or prog.get("landmarks_hash") != lm_hash
                or prog.get("n_probes") != int(len(probe_ranks))):
            sys.exit(f"[s07n] {prog_path} was written for "
                     f"chunk={prog.get('chunk')} n={prog.get('n')} "
                     f"landmarks_hash={str(prog.get('landmarks_hash'))[:12]} "
                     f"n_probes={prog.get('n_probes')} — parameters or the "
                     f"landmark/probe set changed. Delete the pointfield "
                     f"checkpoints to restart.")
        min_amb = prog["min_amb"]
        if prog["done"] and not os.path.exists(field_path):
            sys.exit(f"[s07n] {prog_path} records finished chunks but "
                     f"{field_path} is missing — stale ledger without its "
                     f"artifact; 'resuming' would emit a zero field. Delete "
                     f"{prog_path} to rebuild from scratch.")
    if os.path.exists(field_path) != os.path.exists(used_path):
        sys.exit(f"[s07n] pointfield artifacts out of sync ({field_path} vs "
                 f"{used_path}) — delete both plus {prog_path} to rebuild.")
    if os.path.exists(field_path):
        field = np.lib.format.open_memmap(field_path, mode="r+")
        used = np.lib.format.open_memmap(used_path, mode="r+")
        if (field.dtype != np.float32 or field.shape != (n,)
                or used.dtype != np.uint16 or used.shape != (n,)):
            sys.exit(f"[s07n] stale pointfield memmaps (dtype/shape "
                     f"mismatch; the probe counter is uint16 as of the "
                     f"2026-07-31 fix) — delete {field_path}, {used_path} "
                     f"and {prog_path} to rebuild.")
    else:
        field = np.lib.format.open_memmap(field_path, mode="w+",
                                          dtype=np.float32, shape=(n,))
        used = np.lib.format.open_memmap(used_path, mode="w+",
                                         dtype=np.uint16, shape=(n,))
    for b in range(nb):
        if b in prog["done"]:
            continue
        s, e = b * chunk, min((b + 1) * chunk, n)
        Xc = _load_rows(config.VARIANT, tag, np.arange(s, e))
        mean, n_used = _point_field_chunk(Xc, probe_X,
                                          np.asarray(geo_probe[:, s:e]), min_amb)
        field[s:e] = mean
        used[s:e] = n_used
        field.flush(); used.flush()                  # artifact BEFORE ledger
        prog["done"].append(b)
        _atomic_json(prog_path, prog)
        print(f"[s07n]   pointfield chunk {b + 1}/{nb}", flush=True)

    import pyarrow.parquet as pq
    man_path = os.path.join(_variant_dir(config.VARIANT), "manifest.parquet")
    have = set(pq.read_schema(man_path).names)
    keep_cols = [c for c in ("image_id", "lv95_easting", "lv95_northing")
                 if c in have]
    man = pd.read_parquet(man_path, columns=keep_cols)
    cols = {"geodesic_distortion_mean": np.asarray(field),
            "n_probes_used": np.asarray(used)}
    for c in keep_cols:
        cols[c] = man[c].to_numpy()
    pd.DataFrame(cols).to_parquet(pq_path, index=False)
    # ledger dies with the final write (same lifecycle contract as geodesics)
    if os.path.exists(prog_path):
        os.remove(prog_path)
    print(f"[s07n] wrote {pq_path} (median distortion "
          f"{float(np.nanmedian(np.asarray(field))):.3f})")


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------
def stage_report(args):
    tag = args.tag or config.active_reduction_tag()
    out = _geo_dir(config.VARIANT, tag)
    sum_path = os.path.join(out, "distortion_summary.json")
    if not os.path.exists(sum_path):
        sys.exit(f"[s07n] {sum_path} missing — run the 'distortion' stage first")
    with open(sum_path) as f:
        s = json.load(f)
    L = [f"# Geodesic structure — {config.VARIANT}:{tag}", "",
         f"- landmarks: {s['n_landmarks']} (kept on giant component: "
         f"{s['n_kept']}), s04 kNN k={s['k']}, edge weights = ambient "
         f"euclidean-on-sphere distances",
         f"- landmark pairs scored: {s['n_finite']:,} finite of "
         f"{s['n_pairs']:,} ({s['frac_unreachable_pairs']:.2%} unreachable)", "",
         "## Geodesic vs ambient distortion",
         "| stat | value |", "|---|---|",
         f"| median ratio | {s['ratio_p50']:.3f} |",
         f"| p90 / p95 / p99 | {s['ratio_p90']:.3f} / {s['ratio_p95']:.3f} / "
         f"{s['ratio_p99']:.3f} |",
         f"| max | {s['ratio_max']:.3f} |",
         f"| Spearman(amb, geo) | {s['spearman_amb_geo']:.4f} |", "",
         "## Folds / wormholes",
         f"- fold pairs (amb<=Q{int(s['fold_thresholds']['fold_amb_q']*100)}, "
         f"geo>=Q{int(s['fold_thresholds']['fold_geo_q']*100)}, ratio>="
         f"{s['fold_thresholds']['fold_min_ratio']}): **{s['n_fold_pairs']}** "
         f"({s['fold_pair_fraction']:.4%} of FPS landmark pairs — volume-"
         f"weighted, not image-mass-weighted) -> `fold_pairs.parquet`",
         f"- wormhole pairs: {s['n_wormhole_pairs']} -> `wormhole_pairs.parquet`",
         "", f"**Verdict: {s['verdict']}**", "", f"> rule: {s['verdict_rule']}"]
    if s.get("threshold_overrides"):
        L += ["", "> **WARNING:** fold/wormhole thresholds were "
                  "CLI-overridden (" +
                  ", ".join(sorted(s["threshold_overrides"])) +
                  ") — the battery certifies only the defaults; this "
                  "verdict is exploratory/uncertified."]
    pf = os.path.join(out, "point_distortion_field.parquet")
    if os.path.exists(pf):
        med = float(pd.read_parquet(pf, columns=["geodesic_distortion_mean"])
                    ["geodesic_distortion_mean"].median())
        L += ["", "## Per-point field",
              f"- `point_distortion_field.parquet` (median {med:.3f}) — join on "
              f"row order / LV95 coords for the spatial plate"]
    concords = sorted(p for p in os.listdir(out)
                      if p.startswith("concord_") and p.endswith(".json"))
    if concords:
        L += ["", "## Cross-model geodesic concordance"]
        for cp in concords:
            with open(os.path.join(out, cp)) as f:
                c = json.load(f)
            L += [f"- {c['name']}: Spearman **{c['concordance']['spearman']:.4f}** "
                  f"(null mean {c['concordance']['null_mean']:.4f}, "
                  f"p={c['concordance']['null_p']:.4g})"]
    rp = os.path.join(out, "report.md")
    with open(rp, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[s07n] wrote {rp}")


# ---------------------------------------------------------------------------
# stage: concord (cross-model — certification-gated)
# ---------------------------------------------------------------------------
def _generation_guards(variant_a, variant_b, alignment):
    """Refuse cross-generation mistakes LOUDLY (s07l convention): never mix v1
    and v2 row spaces; the v1 rowmap is forbidden on v2 pairs."""
    a_v2, b_v2 = variant_a.endswith("_v2"), variant_b.endswith("_v2")
    if a_v2 != b_v2:
        sys.exit(f"[s07n] cross-GENERATION pair {variant_a} vs {variant_b} "
                 f"refused — v1 and v2 corpora have different row spaces.")
    if config.VARIANT.endswith("_v2") and not (a_v2 and b_v2):
        sys.exit(f"[s07n] active variant {config.VARIANT} is v2 but the pair is "
                 f"{variant_a} vs {variant_b} (v1 CLI defaults?) — pass all of "
                 f"--variant-a/--variant-b/--tag-a/--tag-b/--alignment explicitly.")
    if a_v2 and variant_a != variant_b:
        if os.path.realpath(alignment) == os.path.realpath(DEFAULT_ALIGNMENT):
            sys.exit(f"[s07n] the v1 rowmap ({DEFAULT_ALIGNMENT}) is FORBIDDEN "
                     f"on v2 rows — pass the v2 image_uid rowmap via --alignment.")


def run_concord(args):
    _require_certified("cross-model geodesic concordance")
    _generation_guards(args.variant_a, args.variant_b, args.alignment)
    name = (f"{args.tag_a}_vs_{args.tag_b}" if args.variant_a == args.variant_b
            else f"{args.variant_a}-{args.tag_a}_vs_{args.variant_b}-{args.tag_b}")
    out = _geo_dir(args.variant_a, args.tag_a)
    jp = os.path.join(out, f"concord_{name}.json")
    if os.path.exists(jp):
        print(f"[s07n] [CHECKPOINT] {jp} exists — skipping concord")
        return
    res = {"name": name, "variant_a": args.variant_a, "tag_a": args.tag_a,
           "variant_b": args.variant_b, "tag_b": args.tag_b,
           "alignment": (args.alignment if args.variant_a != args.variant_b
                         else "identity"),
           "n_landmarks_requested": int(args.landmarks),
           "seed": int(args.seed),
           "ordering": ("landmarks are FPS-selected in variant-a embedding "
                        "space over the aligned rows, so concord(A,B) != "
                        "concord(B,A). Discipline: put the reference/hub "
                        "variant as A, or run both orders and report both."),
           "pair_weighting": ("FPS-landmark pairs (volume-weighted over the "
                              "manifold's extent; over-represents the sparse "
                              "periphery — NOT corpus-image-mass-weighted)"),
           "started": time.strftime("%F %T")}
    onedir = sorted({v for v in (args.variant_a, args.variant_b)
                     if v in ONE_DIRECTIONAL_VARIANTS})
    if onedir:
        res["one_directional_control"] = {
            "variants": onedir,
            "rule": ("D17/amendment #4: geodesic concordance with a one-"
                     "directional control backbone may FALSIFY but may not "
                     "positively confirm representation-generality.")}
        print(f"[s07n] NOTE: {onedir} is a one-directional control (falsifier only).")

    ia, ib = aligned_row_indices(args.variant_a, args.variant_b, args.alignment)

    # ---- shared landmark set: FPS in variant-a space over the aligned rows ---
    lm_path = os.path.join(out, f"concord_{name}_landmarks.parquet")
    if os.path.exists(lm_path):
        lmdf = pd.read_parquet(lm_path)
    else:
        rng = np.random.default_rng(args.seed)
        pool_size = min(args.pool_size, len(ia))
        sel = np.sort(rng.choice(len(ia), pool_size, replace=False))
        X = _load_rows(args.variant_a, args.tag_a, ia[sel])
        # same guard as stage_landmarks: a dead all-zero embedding row
        # survives the defensive re-norm as the zero vector — a sqrt(2)-
        # distant fake landmark candidate (2026-07-31 review finding 7a).
        ok = np.isfinite(X).all(axis=1) & (np.linalg.norm(X, axis=1) > 0.5)
        if not ok.all():
            X, sel = X[ok], sel[ok]
            print(f"[s07n]   dropped {int((~ok).sum())} zero/non-finite pool rows")
        picked, radii = _fps_select(X, args.landmarks, args.seed, args.fps_quantile)
        lmdf = pd.DataFrame({"fps_rank": np.arange(len(picked)),
                             "row_a": ia[sel[picked]], "row_b": ib[sel[picked]],
                             "fps_radius": radii})
        lmdf.to_parquet(lm_path, index=False)
        print(f"[s07n] wrote {lm_path}")

    res["n_landmarks"] = int(len(lmdf))

    # ---- per-side landmark geodesic matrices (sequential; graphs are big) ----
    geos = {}
    for side, variant, tag, rows in (
            ("a", args.variant_a, args.tag_a, lmdf["row_a"].to_numpy(np.int64)),
            ("b", args.variant_b, args.tag_b, lmdf["row_b"].to_numpy(np.int64))):
        mpath = os.path.join(out, f"concord_{name}_geo_{side}.npy")
        smeta_path = os.path.join(out, f"concord_{name}_geo_{side}_meta.json")
        rows_hash = _hash_rows(rows)
        if os.path.exists(mpath):
            if not os.path.exists(smeta_path):
                sys.exit(f"[s07n] {mpath} exists without its meta sidecar "
                         f"{smeta_path} — unverifiable cache (which landmark "
                         f"set produced it?). Delete the concord_{name}_* "
                         f"artifacts and re-run.")
            with open(smeta_path) as f:
                sm = json.load(f)
            if sm.get("rows_hash") != rows_hash:
                sys.exit(f"[s07n] cached {mpath} was computed for a "
                         f"DIFFERENT landmark set (rows sha256 "
                         f"{str(sm.get('rows_hash'))[:12]} != current "
                         f"{rows_hash[:12]}) — concord_{name}_landmarks."
                         f"parquet was regenerated after the matrix. Delete "
                         f"the concord_{name}_* artifacts and re-run.")
            geos[side] = np.load(mpath).astype(np.float64)
            res[f"k_{side}"] = sm.get("k")
            res[f"k_file_{side}"] = sm.get("k_file")
            res[f"n_off_component_{side}"] = sm.get("n_off_component")
            res[f"max_asymmetry_{side}"] = sm.get("max_asymmetry")
            continue
        if args.k is not None:
            k_file = k_use = int(args.k)
        else:
            bk = _best_k(variant, tag)
            if bk is None:
                sys.exit(f"[s07n] no s04 kNN graph for {variant}:{tag} — "
                         f"run step 4")
            k_file, k_use = bk
        pn, pdist = _knn_paths(variant, tag, k_file)
        for p in (pn, pdist):
            if not os.path.exists(p):
                sys.exit(f"[s07n] s04 kNN artifact missing: {p} — run step 4 "
                         f"first")
        fp = config.pt_set_fingerprint([pn, pdist]) + f"|k_use={k_use}"
        G, n = _distance_graph(variant, tag, k_file, k_use)
        ck_prefix = os.path.join(out, f"concord_{name}_dijkstra_{side}")
        geo, reach, _, max_asym = _landmark_geodesic_matrix(
            G, rows, batch=args.batch, ckpt_prefix=ck_prefix, input_fp=fp)
        del G
        # mark off-component landmarks as unreachable on THIS side; the core
        # drops pairs non-finite on either side symmetrically.
        off = reach < REACH_MIN_FRAC * n
        geo[off, :] = np.inf
        geo[:, off] = np.inf
        np.fill_diagonal(geo, 0.0)
        _atomic_save_npy(mpath, geo.astype(np.float32))
        _atomic_json(smeta_path, {
            "k": int(k_use), "k_file": int(k_file), "n": int(n),
            "n_off_component": int(off.sum()),
            "max_asymmetry": float(max_asym), "rows_hash": rows_hash,
            "input_fingerprint": fp, "created": time.strftime("%F %T")})
        res[f"k_{side}"] = int(k_use)
        res[f"k_file_{side}"] = int(k_file)
        res[f"n_off_component_{side}"] = int(off.sum())
        res[f"max_asymmetry_{side}"] = float(max_asym)
        geos[side] = geo
        # ledger + partial die with the final side matrix (finding 2)
        for stale in (ck_prefix + "_progress.json",
                      ck_prefix + "_matrix_partial.npy"):
            if os.path.exists(stale):
                os.remove(stale)

    print(f"[s07n] scoring concordance ({args.n_perm} permutations) ...")
    res["concordance"] = _concord_core(geos["a"], geos["b"], args.n_perm, args.seed)
    c = res["concordance"]
    res["elapsed_note"] = time.strftime("%F %T")
    _atomic_json(jp, res)
    md = [f"# Geodesic concordance: {args.variant_a}:{args.tag_a} vs "
          f"{args.variant_b}:{args.tag_b}", "",
          f"Shared landmarks: {len(lmdf)} (FPS in variant-a space over "
          f"confidently-aligned rows; alignment: {res['alignment']})", "",
          "| index | value | null |", "|---|---|---|",
          f"| landmark-pair geodesic Spearman | **{c['spearman']:.4f}** | "
          f"mean {c['null_mean']:.4f}, p95 {c['null_p95']:.4f}, "
          f"p={c['null_p']:.4g} |",
          f"| Pearson (log distances) | {c['pearson_log']:.4f} | |",
          f"| pairs scored | {c['n_pairs_scored']:,} "
          f"({c['frac_pairs_dropped']:.2%} dropped non-finite) | |", "",
          "Landmark pairs are FPS-volume-weighted (periphery over-"
          "represented, not image-mass-weighted). Landmark selection runs in "
          "variant-a space, so concord(A,B) != concord(B,A) — keep the "
          "reference/hub variant as A, or run both orders and report both.",
          "",
          "Compare against the within-model ceiling (same backbone, native vs "
          "pca256 self-pair) before interpreting — the s07l reading discipline."]
    if "one_directional_control" in res:
        md += ["", f"> **ONE-DIRECTIONAL CONTROL PAIR**: "
                   f"{res['one_directional_control']['rule']}"]
    with open(jp.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s07n] Spearman {c['spearman']:.4f} (null mean {c['null_mean']:.4f}, "
          f"p={c['null_p']:.4g}) -> {jp}")


# ---------------------------------------------------------------------------
# known-answer battery (certification + selftest)
# ---------------------------------------------------------------------------
def _rot(d_in, d_out, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d_out, d_in)))
    return Q[:, :d_in]


def gen_swissroll(n, seed, D=10, noise=0.03):
    """Classic swiss roll (1.5 turns) rotated into D dims. Truth: the analytic
    UNROLLED coordinates (s(t), h) — the roll is developable and the unrolled
    domain is a convex rectangle, so euclidean-in-(s,h) IS the true geodesic."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0, 1, n))
    h = rng.uniform(0.0, 21.0, n)
    X3 = np.stack([t * np.cos(t), h, t * np.sin(t)], axis=1)
    s = 0.5 * (t * np.sqrt(1.0 + t ** 2) + np.arcsinh(t))
    Q = _rot(3, D, rng)
    X = (X3 @ Q.T + noise * rng.standard_normal((n, D))).astype(np.float64)
    return X, np.stack([s, h], axis=1)


def gen_blob(n, seed, d_int=6, D=10, noise=0.0):
    """Flat gaussian blob (intrinsic d_int) rotated into D dims: geodesic ~=
    ambient, distortion ~1, zero folds."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d_int))
    Q = _rot(d_int, D, rng)
    return (Z @ Q.T + noise * rng.standard_normal((n, D))).astype(np.float64)


def _trunc_gauss_2d(n, sigma, rmax, rng):
    """2-d gaussian TRUNCATED at radius rmax (resample rejects): the blob rim
    is hard, so growing n can never grow tails that bridge a gap — the failure
    mode the full-scale battery caught (untruncated 9k-point blobs tail-bridged
    a 2.5-sigma-unit gap through sparse-rim kNN edges, geodesic 3.2 not 22)."""
    out = sigma * rng.standard_normal((n, 2))
    for _ in range(100):
        bad = np.linalg.norm(out, axis=1) > rmax
        if not bad.any():
            return out
        out[bad] = sigma * rng.standard_normal((int(bad.sum()), 2))
    sys.exit("[s07n] _trunc_gauss_2d failed to converge — rmax/sigma too tight")


def gen_neck(n, seed, D=10):
    """Two truncated 2-d blobs (sigma 0.3, hard rim at 0.6) at (0,0) and
    (2.5,0) joined ONLY by a thin detour neck (0,0.3)->(0,10)->(2.5,10)->
    (2.5,0.3), path length ~22 vs cross-blob ambient ~2.5 -> detour ratio ~9
    at every battery scale. Labels: 0/1 = blobs, 2 = neck."""
    rng = np.random.default_rng(seed)
    n_blob = int(n * 0.45)
    n_neck = n - 2 * n_blob
    A = np.array([0.0, 0.0]) + _trunc_gauss_2d(n_blob, 0.3, 0.6, rng)
    B = np.array([2.5, 0.0]) + _trunc_gauss_2d(n_blob, 0.3, 0.6, rng)
    verts = np.array([[0.0, 0.3], [0.0, 10.0], [2.5, 10.0], [2.5, 0.3]])
    seg = np.diff(verts, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    u = rng.uniform(0.0, cum[-1], n_neck)
    which = np.clip(np.searchsorted(cum, u, side="right") - 1, 0, len(seg) - 1)
    frac = (u - cum[which]) / seglen[which]
    neck = verts[which] + frac[:, None] * seg[which] \
        + 0.05 * rng.standard_normal((n_neck, 2))
    X2 = np.concatenate([A, B, neck])
    labels = np.concatenate([np.zeros(n_blob), np.ones(n_blob),
                             np.full(n_neck, 2)]).astype(np.int32)
    Q = _rot(2, D, rng)
    X = (X2 @ Q.T + 0.01 * rng.standard_normal((n, D))).astype(np.float64)
    return X, labels


def _exact_knn(X, k, chunk=512):
    """Chunked exact euclidean kNN (query-chunk x n transient, never a full
    n x n materialization) — the battery's stand-in for the s04 artifact."""
    n = len(X)
    sq = np.einsum("ij,ij->i", X, X)
    nbr = np.empty((n, k), dtype=np.int32)
    dist = np.empty((n, k), dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        D2 = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)
        np.maximum(D2, 0.0, out=D2)
        D2[np.arange(e - s), np.arange(s, e)] = np.inf   # drop self
        idx = np.argpartition(D2, k, axis=1)[:, :k]
        dsub = np.take_along_axis(D2, idx, axis=1)
        order = np.argsort(dsub, axis=1)
        nbr[s:e] = np.take_along_axis(idx, order, axis=1)
        dist[s:e] = np.sqrt(np.take_along_axis(dsub, order, axis=1))
    return nbr, dist


def _battery_instrument(X, L, k, seed, fps_quantile=0.98):
    """The REAL core chain on an in-memory dataset: exact kNN -> symmetric
    distance graph -> robust FPS -> batched multi-source Dijkstra -> pair table
    (exactly the functions the production stages call)."""
    n = len(X)
    nbr, dist = _exact_knn(X, k)
    G = _graph_from_knn_dist(nbr, dist, n)
    lm, _ = _fps_select(X, L, seed, fps_quantile)
    geo, reach, _, _ = _landmark_geodesic_matrix(G, lm, batch=max(16, L // 4))
    kept = np.flatnonzero(reach >= REACH_MIN_FRAC * n)
    amb = _pairwise_ambient(X[lm])
    pairs = _pair_table(geo, amb, kept)
    return {"lm": lm, "kept": kept, "geo": geo, "amb": amb, "pairs": pairs,
            "G": G, "n": n}


def _row(check, status, measured, expected, note=""):
    return {"check": check, "status": status, "measured": str(measured),
            "expected": str(expected), "note": note}


def run_battery(scale, out_root, seed, write_marker):
    """Known-answer battery. 0 FAIL at scale='full' (+ write_marker) writes
    GEODESIC_BATTERY_CERTIFIED.marker (the verdict gate)."""
    # P=24 probes at BOTH scales: at P=12 the tiny-scale roll point-field
    # median was probe-set-unstable (seed-7 flake); 24 probes hold the
    # roll/blob separation at 1.6-1.8x across seeds.
    if scale == "tiny":
        n, L, k, n_perm, P = 1500, 48, 12, 120, 24
    else:
        n, L, k, n_perm, P = 20_000, 192, 15, 300, 24
    os.makedirs(out_root, exist_ok=True)
    rows = []
    t0 = time.time()

    # ---- swiss roll: known unrolled distances + fold detection --------------
    print(f"[s07n] battery: swissroll (n={n:,}, L={L}, k={k})", flush=True)
    X, truth2d = gen_swissroll(n, seed)
    r = _battery_instrument(X, L, k, seed)
    kept, geo, amb, pairs = r["kept"], r["geo"], r["amb"], r["pairs"]
    reach_frac = len(kept) / L
    rows.append(_row("swissroll_graph_connected",
                     "PASS" if reach_frac >= 0.99 else "FAIL",
                     f"{reach_frac:.3f}", ">= 0.99 of landmarks reach the graph",
                     "a shattered roll graph invalidates the rest"))
    lmk = r["lm"][kept]
    true_geo = _pairwise_ambient(truth2d[lmk])       # flat unrolled metric
    iu = np.triu_indices(len(kept), 1)
    g = geo[np.ix_(kept, kept)][iu]
    tg = true_geo[iu]
    m = np.isfinite(g) & (tg > 1e-9)
    from scipy import stats as _st
    sp_known = float(_st.spearmanr(g[m], tg[m]).statistic)
    relerr = float(np.median(np.abs(g[m] / tg[m] - 1.0)))
    rows.append(_row("swissroll_known_answer_spearman",
                     "PASS" if sp_known >= 0.98 else "FAIL",
                     f"{sp_known:.4f}", ">= 0.98",
                     "graph geodesics must rank-recover the analytic unrolled "
                     "distances"))
    rows.append(_row("swissroll_known_answer_medrelerr",
                     "PASS" if relerr <= 0.15 else "FAIL",
                     f"{relerr:.4f}", "<= 0.15 median |graph/true - 1|"))
    summ = _pair_summary(pairs)
    folds, worms, _ = _detect_folds(pairs)
    verdict, fold_frac = _fold_verdict(len(folds), summ["n_finite"],
                                       summ["ratio_p95"])
    rows.append(_row("swissroll_distortion_signal",
                     "PASS" if summ["ratio_p95"] >= 2.0 else "FAIL",
                     f"p95 ratio {summ['ratio_p95']:.3f}", ">= 2.0",
                     "geodesic >> ambient across the roll"))
    rows.append(_row("swissroll_verdict_folded",
                     "PASS" if verdict == "folded" else "FAIL",
                     f"{verdict} (fold_frac {fold_frac:.4f})", "folded"))
    if len(folds):
        # truth: a flagged pair is a REAL fold iff its analytic detour ratio
        # (true unrolled / ambient) also clears the flag bar.
        fa = folds["ka"].to_numpy()
        fb = folds["kb"].to_numpy()
        true_ratio = true_geo[fa, fb] / np.maximum(amb[np.ix_(kept, kept)][fa, fb], 1e-9)
        prec = float((true_ratio >= FOLD_MIN_RATIO).mean())
        rows.append(_row("swissroll_fold_precision",
                         "PASS" if prec >= 0.9 else "FAIL",
                         f"{prec:.3f} over {len(folds)} flagged", ">= 0.90",
                         "flagged folds must be genuinely folded pairs "
                         "(analytic truth)"))
        truly = (true_geo[iu] / np.maximum(amb[np.ix_(kept, kept)][iu], 1e-9)
                 >= FOLD_MIN_RATIO)
        flag_set = set(zip(fa.tolist(), fb.tolist()))
        flagged_mask = np.array([(a_, b_) in flag_set
                                 for a_, b_ in zip(iu[0], iu[1])])
        recall = float(flagged_mask[truly].mean()) if truly.any() else float("nan")
        rows.append(_row("swissroll_fold_recall", "INFO",
                         f"{recall:.3f} of {int(truly.sum())} truly-folded pairs",
                         "informational (the flag is quantile-bounded by design)"))
    else:
        rows.append(_row("swissroll_fold_precision", "FAIL", "0 flagged",
                         "> 0 fold pairs on a swiss roll"))
    # per-point field: roll must read clearly more distorted than the blob
    # (probe rows to ALL points are recomputed here — cheap at battery scale)
    probes = kept[:P]
    geo_probe_rows = _dijkstra_rows(r["G"], r["lm"][probes])
    amb_med = float(np.median(amb[np.triu_indices(L, 1)]))
    pf_roll, _ = _point_field_chunk(X, X[r["lm"][probes]], geo_probe_rows,
                                    0.1 * amb_med)
    med_roll = float(np.nanmedian(pf_roll))

    # ---- flat blob: distortion ~1, zero folds -------------------------------
    print(f"[s07n] battery: blob", flush=True)
    Xb = gen_blob(n, seed + 1)
    rb = _battery_instrument(Xb, L, k, seed + 1)
    summ_b = _pair_summary(rb["pairs"])
    folds_b, _, _ = _detect_folds(rb["pairs"])
    verdict_b, fold_frac_b = _fold_verdict(len(folds_b), summ_b["n_finite"],
                                           summ_b["ratio_p95"])
    rows.append(_row("blob_verdict_near_isometric",
                     "PASS" if verdict_b == "near-isometric" else "FAIL",
                     f"{verdict_b} (p95 {summ_b['ratio_p95']:.3f}, "
                     f"folds {len(folds_b)})", "near-isometric"))
    rows.append(_row("blob_median_ratio",
                     "PASS" if summ_b["ratio_p50"] <= 1.4 else "FAIL",
                     f"{summ_b['ratio_p50']:.3f}", "<= 1.4 (distortion ~1)"))
    rows.append(_row("blob_zero_folds",
                     "PASS" if len(folds_b) == 0 else "FAIL",
                     f"{len(folds_b)}", "0 flagged fold pairs"))
    probes_b = rb["kept"][:P]
    geo_probe_b = _dijkstra_rows(rb["G"], rb["lm"][probes_b])
    amb_med_b = float(np.median(rb["amb"][np.triu_indices(L, 1)]))
    pf_blob, _ = _point_field_chunk(Xb, Xb[rb["lm"][probes_b]], geo_probe_b,
                                    0.1 * amb_med_b)
    med_blob = float(np.nanmedian(pf_blob))
    rows.append(_row("pointfield_roll_vs_blob",
                     "PASS" if med_roll >= 1.4 * med_blob else "FAIL",
                     f"roll {med_roll:.3f} vs blob {med_blob:.3f}",
                     "roll median point distortion >= 1.4x blob",
                     "the per-point field must separate folded from flat"))

    # ---- neck: cross-blob pairs flagged as folds ----------------------------
    print(f"[s07n] battery: neck", flush=True)
    Xn, lab = gen_neck(n, seed + 2)
    rn = _battery_instrument(Xn, L, k, seed + 2)
    summ_n = _pair_summary(rn["pairs"])
    folds_n, _, _ = _detect_folds(rn["pairs"])
    verdict_n, _ = _fold_verdict(len(folds_n), summ_n["n_finite"],
                                 summ_n["ratio_p95"])
    rows.append(_row("neck_verdict_folded",
                     "PASS" if verdict_n == "folded" else "FAIL",
                     f"{verdict_n} ({len(folds_n)} folds)", "folded"))
    lm_lab = lab[rn["lm"][rn["kept"]]]
    fp_ = folds_n["ka"].to_numpy()
    fq_ = folds_n["kb"].to_numpy()
    both_blob = (lm_lab[fp_] < 2) & (lm_lab[fq_] < 2)
    cross = both_blob & (lm_lab[fp_] != lm_lab[fq_])
    prec_n = float(cross.sum() / max(both_blob.sum(), 1))
    rows.append(_row("neck_fold_blob_precision",
                     "PASS" if (both_blob.sum() > 0 and prec_n >= 0.8) else "FAIL",
                     f"{prec_n:.3f} ({int(cross.sum())}/{int(both_blob.sum())} "
                     f"blob-blob flags cross)", ">= 0.80 of blob-blob flags are "
                     "cross-blob"))
    iu_n = np.triu_indices(len(rn["kept"]), 1)
    cross_all = ((lm_lab[iu_n[0]] < 2) & (lm_lab[iu_n[1]] < 2)
                 & (lm_lab[iu_n[0]] != lm_lab[iu_n[1]]))
    flag_set_n = set(zip(fp_.tolist(), fq_.tolist()))
    flagged_n = np.array([(a_, b_) in flag_set_n
                          for a_, b_ in zip(iu_n[0], iu_n[1])])
    recall_n = float(flagged_n[cross_all].mean()) if cross_all.any() else 0.0
    rows.append(_row("neck_cross_blob_recall",
                     "PASS" if recall_n >= 0.5 else "FAIL",
                     f"{recall_n:.3f} of {int(cross_all.sum())} cross-blob pairs",
                     ">= 0.50 flagged"))

    # ---- concordance: same manifold twice vs unrelated ----------------------
    print(f"[s07n] battery: concordance", flush=True)
    rngc = np.random.default_rng(seed + 3)
    Qa = _rot(10, 12, rngc)
    Qb = _rot(10, 12, rngc)
    Xa = Xn @ Qa.T
    Xc = Xn @ Qb.T + 0.02 * rngc.standard_normal((n, 12))
    lm_shared = rn["lm"]                      # identity alignment (same rows)
    nbr_a, dist_a = _exact_knn(Xa, k)
    Ga = _graph_from_knn_dist(nbr_a, dist_a, n)
    geo_a, _, _, _ = _landmark_geodesic_matrix(Ga, lm_shared, batch=max(16, L // 4))
    nbr_c, dist_c = _exact_knn(Xc, k)
    Gc = _graph_from_knn_dist(nbr_c, dist_c, n)
    geo_c, _, _, _ = _landmark_geodesic_matrix(Gc, lm_shared, batch=max(16, L // 4))
    same = _concord_core(geo_a, geo_c, n_perm, seed + 3)
    rows.append(_row("concord_same_manifold_high",
                     "PASS" if same["spearman"] >= 0.9 else "FAIL",
                     f"{same['spearman']:.4f}", ">= 0.90",
                     "two rotations of one manifold = within-model ceiling"))
    rows.append(_row("concord_same_manifold_beats_null",
                     "PASS" if same["null_p"] <= 0.02 else "FAIL",
                     f"p={same['null_p']:.4g} (null mean {same['null_mean']:.4f})",
                     "p <= 0.02 vs the landmark-permutation null"))
    Xu = np.random.default_rng(seed + 4).standard_normal((n, 10))
    nbr_u, dist_u = _exact_knn(Xu, k)
    Gu = _graph_from_knn_dist(nbr_u, dist_u, n)
    geo_u, _, _, _ = _landmark_geodesic_matrix(Gu, lm_shared, batch=max(16, L // 4))
    unrel = _concord_core(geo_a, geo_u, n_perm, seed + 4)
    rows.append(_row("concord_unrelated_within_null",
                     "PASS" if (unrel["null_p"] > 0.05
                                and abs(unrel["spearman"]) <= 0.3) else "FAIL",
                     f"spearman {unrel['spearman']:.4f}, p={unrel['null_p']:.4g}",
                     "|spearman| <= 0.3 and p > 0.05",
                     "unrelated geometry must not read as concordant"))

    # ---- checkpoint / lifecycle / gate gauntlet -----------------------------
    # (2026-07-31 review findings 1-5, 7c — these guards are part of the
    # certified instrument; batteries only get stronger.)
    print(f"[s07n] battery: checkpoint & gate gauntlet", flush=True)
    import tempfile as _tf
    with _tf.TemporaryDirectory(prefix="s07n_ckpt_") as ctd:
        nn = 400
        Xs = gen_blob(nn, seed + 7, d_int=4, D=8)
        nbr_s, dist_s = _exact_knn(Xs, 8)
        Gs = _graph_from_knn_dist(nbr_s, dist_s, nn)
        # prefix-slice equivalence: the first-8-columns of a k=12 exact kNN
        # build the SAME graph as a direct k=8 build (the _best_k oversize-
        # file slice relies on sorted neighbor columns).
        nbr12, dist12 = _exact_knn(Xs, 12)
        G_sl = _graph_from_knn_dist(nbr12[:, :8], dist12[:, :8], nn)
        diff_nnz = int((G_sl != Gs).nnz)
        rows.append(_row("knn_prefix_slice_equiv",
                         "PASS" if diff_nnz == 0 else "FAIL",
                         f"diff nnz {diff_nnz}", "identical CSR graphs",
                         "k-file prefix slice must equal the direct k build"))
        lm_s, _ = _fps_select(Xs, 24, seed + 7, 0.98)
        ref_geo, _, _, _ = _landmark_geodesic_matrix(Gs, lm_s, batch=8)
        pfx = os.path.join(ctd, "dijkstra")
        fp0 = "battery-fp-v1"
        geo1, _, _, _ = _landmark_geodesic_matrix(Gs, lm_s, batch=8,
                                                  ckpt_prefix=pfx,
                                                  input_fp=fp0)
        with open(pfx + "_progress.json") as f:
            pr = json.load(f)
        pr["done"] = pr["done"][:-2]             # simulate an interruption
        with open(pfx + "_progress.json", "w") as f:
            json.dump(pr, f)
        geo2, _, _, _ = _landmark_geodesic_matrix(Gs, lm_s, batch=8,
                                                  ckpt_prefix=pfx,
                                                  input_fp=fp0)
        ok_res = (np.array_equal(geo1, ref_geo)
                  and np.array_equal(geo2, ref_geo))
        rows.append(_row("ckpt_resume_exact",
                         "PASS" if ok_res else "FAIL",
                         "resumed == uninterrupted" if ok_res else "MISMATCH",
                         "bit-identical matrix after ledger-resume"))
        lm_alt = lm_s.copy()
        lm_alt[0] = int((lm_alt[0] + 1) % nn)
        try:
            _landmark_geodesic_matrix(Gs, lm_alt, batch=8,
                                      ckpt_prefix=pfx, input_fp=fp0)
            ok_h = False
        except SystemExit:
            ok_h = True
        rows.append(_row("ckpt_landmark_hash_guard",
                         "PASS" if ok_h else "FAIL",
                         "refused" if ok_h else "resumed against changed rows",
                         "refuse resume when the landmark set changed",
                         "same L, one row swapped — the silent-mix scenario"))
        try:
            _landmark_geodesic_matrix(Gs, lm_s, batch=8,
                                      ckpt_prefix=pfx,
                                      input_fp="battery-fp-v2")
            ok_f = False
        except (SystemExit, RuntimeError):
            ok_f = True
        rows.append(_row("ckpt_fingerprint_guard",
                         "PASS" if ok_f else "FAIL",
                         "refused" if ok_f else "resumed on changed inputs",
                         "refuse resume when the kNN-input fingerprint "
                         "changed"))
        os.remove(pfx + "_matrix_partial.npy")
        try:
            _landmark_geodesic_matrix(Gs, lm_s, batch=8,
                                      ckpt_prefix=pfx, input_fp=fp0)
            ok_s = False
        except SystemExit:
            ok_s = True
        rows.append(_row("ckpt_stale_ledger_guard",
                         "PASS" if ok_s else "FAIL",
                         "refused" if ok_s else "emitted an all-inf resume",
                         "ledger without partial matrix must refuse, not "
                         "skip-to-inf"))
    # upfront int32 edge-ceiling refusal (shape-only; broadcast fakes carry no
    # memory, so surviving to any allocation would itself be the failure)
    big_nbr = np.broadcast_to(np.int32(0), (12_000_000, 100))
    big_dist = np.broadcast_to(np.float64(0.1), (12_000_000, 100))
    try:
        _graph_from_knn_dist(big_nbr, big_dist, 12_000_000)
        ok_c = False
    except SystemExit:
        ok_c = True
    rows.append(_row("edge_ceiling_upfront",
                     "PASS" if ok_c else "FAIL",
                     "refused from shape" if ok_c else "not refused",
                     "2*n*k >= 2^31 refused before any allocation"))
    with _tf.TemporaryDirectory(prefix="s07n_bestk_") as ktd:
        def _touch(p):
            open(p, "w").close()
        _touch(os.path.join(ktd, "distances_k200_t.npy"))
        r1 = _best_k_in_dir(ktd, "t")            # orphan half -> None
        _touch(os.path.join(ktd, "neighbors_k200_t.npy"))
        r2 = _best_k_in_dir(ktd, "t")            # oversize pair -> slice
        _touch(os.path.join(ktd, "neighbors_k100_t.npy"))
        _touch(os.path.join(ktd, "distances_k100_t.npy"))
        r3 = _best_k_in_dir(ktd, "t")            # exact fit wins
        ok_bk = (r1 is None and r2 == (200, 100) and r3 == (100, 100))
        rows.append(_row("best_k_existing_files_only",
                         "PASS" if ok_bk else "FAIL",
                         f"{r1} / {r2} / {r3}",
                         "None / (200, 100) / (100, 100)",
                         "never return a k whose artifacts don't exist"))
    ok_g = (_threshold_overrides(**_certified_defaults()) == {})
    ov = _threshold_overrides(FOLD_AMB_Q, FOLD_GEO_Q, 1.05,
                              WORM_AMB_Q, WORM_GEO_Q)
    ok_g = ok_g and set(ov) == {"fold_min_ratio"}
    rows.append(_row("threshold_override_detection",
                     "PASS" if ok_g else "FAIL",
                     f"defaults -> clean; min_ratio=1.05 -> {sorted(ov)}",
                     "defaults clean; any deviation flagged",
                     "an overridden-threshold verdict is stamped "
                     "'uncertified-thresholds', never certified"))
    mk_ok = {"fold_defaults": _certified_defaults(),
             "verdict_constants": _verdict_constants(),
             "verdict_rule": VERDICT_RULE}
    mk_bad = json.loads(json.dumps(mk_ok))
    mk_bad["fold_defaults"]["fold_min_ratio"] = 1.05
    ok_m = (_marker_defaults_current(mk_ok)
            and not _marker_defaults_current(mk_bad))
    rows.append(_row("marker_constants_binding",
                     "PASS" if ok_m else "FAIL",
                     f"current -> {_marker_defaults_current(mk_ok)}, "
                     f"perturbed -> {_marker_defaults_current(mk_bad)}",
                     "marker valid only for the exact certified constants"))
    rngp = np.random.default_rng(seed + 8)
    _, used_ = _point_field_chunk(
        rngp.standard_normal((10, 3)), rngp.standard_normal((300, 3)),
        np.abs(rngp.standard_normal((300, 10))) + 1.0, 0.0)
    ok_u = (used_.dtype == np.uint16 and int(used_.min()) == 300)
    rows.append(_row("pointfield_probe_count_no_wrap",
                     "PASS" if ok_u else "FAIL",
                     f"dtype {used_.dtype}, n_used {int(used_.min())}/300",
                     "uint16 counter, 300 probes counted exactly",
                     "uint8 would silently wrap 300 -> 44"))

    # ---- report + marker ----------------------------------------------------
    n_pass = sum(r_["status"] == "PASS" for r_ in rows)
    n_fail = sum(r_["status"] == "FAIL" for r_ in rows)
    n_info = sum(r_["status"] == "INFO" for r_ in rows)
    report = {"scale": scale, "n": n, "L": L, "k": k, "n_perm": n_perm,
              "seed": seed, "verdict_rule": VERDICT_RULE,
              "fold_defaults": _certified_defaults(),
              "verdict_constants": _verdict_constants(),
              "summary": {"PASS": n_pass, "FAIL": n_fail, "INFO": n_info},
              "elapsed_s": round(time.time() - t0, 1), "checks": rows}
    jp = os.path.join(out_root, "geodesics_battery_report.json")
    with open(jp, "w") as f:
        json.dump(report, f, indent=2)
    md = ["# Geodesic instrument known-answer battery", "",
          f"- scale **{scale}** (n={n:,}/dataset, L={L} landmarks, k={k}); "
          f"CPU-only, same core functions as the production stages",
          f"- result: **{n_pass} PASS / {n_fail} FAIL / {n_info} INFO**", "",
          "| check | status | measured | expected |", "|---|---|---|---|"]
    for r_ in rows:
        md.append(f"| {r_['check']} | **{r_['status']}** | {r_['measured']} | "
                  f"{r_['expected']} |")
    with open(os.path.join(out_root, "geodesics_battery_report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s07n] battery: {n_pass} PASS / {n_fail} FAIL / {n_info} INFO "
          f"({report['elapsed_s']}s) -> {jp}")

    if write_marker and scale == "full":
        if n_fail == 0:
            with open(CERT_MARKER, "w") as f:
                json.dump({"certified": time.strftime("%F %T"), "scale": scale,
                           "n": n, "L": L, "k": k,
                           # the marker BINDS the certified constants: editing
                           # any of them uncertifies until the battery re-runs
                           # (checked by _require_certified / battery
                           # marker_constants_binding)
                           "fold_defaults": _certified_defaults(),
                           "verdict_constants": _verdict_constants(),
                           "verdict_rule": VERDICT_RULE,
                           "summary": report["summary"],
                           "report": jp}, f, indent=2)
            print(f"[s07n] CERTIFIED — wrote {CERT_MARKER}")
        else:
            print(f"[s07n] NOT certified ({n_fail} FAIL) — marker NOT written")
    elif scale == "full":
        print("[s07n] (marker suppressed: non-default --out-root)")
    return n_fail


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="s07n: geodesic structure of the embedding manifold "
                    "(landmark Dijkstra on the s04 kNN graph)")
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer battery at tiny scale (n<=3000, CPU, "
                         "no marker, no real artifacts touched)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tag", default=None,
                        help="reduction tag (default: active, e.g. native4096)")
    common.add_argument("--k", type=int, default=None,
                        help="s04 kNN k (default: best available capped at 100)")
    common.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    common.add_argument("--landmarks", type=int, default=2000)
    common.add_argument("--pool-size", type=int, default=200_000)
    common.add_argument("--fps-quantile", type=float, default=0.98)
    common.add_argument("--batch", type=int, default=50,
                        help="Dijkstra sources per batch (checkpoint unit)")
    common.add_argument("--probes", type=int, default=32,
                        help="probe landmarks kept as full distance rows for "
                             "the per-point field")
    fold = argparse.ArgumentParser(add_help=False)
    fold.add_argument("--fold-amb-q", type=float, default=FOLD_AMB_Q)
    fold.add_argument("--fold-geo-q", type=float, default=FOLD_GEO_Q)
    fold.add_argument("--fold-min-ratio", type=float, default=FOLD_MIN_RATIO)
    fold.add_argument("--worm-amb-q", type=float, default=WORM_AMB_Q)
    fold.add_argument("--worm-geo-q", type=float, default=WORM_GEO_Q)

    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("landmarks", parents=[common])
    sub.add_parser("geodesics", parents=[common])
    sub.add_parser("distortion", parents=[common, fold])
    pf = sub.add_parser("pointfield", parents=[common])
    pf.add_argument("--field-chunk", type=int, default=100_000)
    pf.add_argument("--field-min-amb", type=float, default=None,
                    help="min ambient distance for a probe to count "
                         "(default: 0.1 x median landmark-pair ambient)")
    sub.add_parser("report", parents=[common])
    al = sub.add_parser("all", parents=[common, fold])
    al.add_argument("--field-chunk", type=int, default=100_000)
    al.add_argument("--field-min-amb", type=float, default=None)
    co = sub.add_parser("concord", parents=[common])
    co.add_argument("--variant-a", default="7b")
    co.add_argument("--tag-a", default="native4096")
    co.add_argument("--variant-b", default="vjepa2")
    co.add_argument("--tag-b", default="native1664")
    co.add_argument("--alignment", default=os.environ.get(
        "CROSS_VARIANT_ALIGNMENT", DEFAULT_ALIGNMENT))
    co.add_argument("--n-perm", type=int, default=300)
    ce = sub.add_parser("certify")
    ce.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ce.add_argument("--out-root", default=os.path.join(
        config.BASE_DIR, "outputs_synthetic", "geodesics_battery"),
        help="battery output dir; the marker is written ONLY at the default")
    args = ap.parse_args()

    if args.selftest:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="s07n_selftest_") as td:
            n_fail = run_battery("tiny", td, seed=config.RANDOM_STATE,
                                 write_marker=False)
        print(f"[s07n] selftest {'PASS' if n_fail == 0 else 'FAIL'}")
        sys.exit(0 if n_fail == 0 else 1)

    if args.cmd is None:
        ap.error("choose a stage subcommand (landmarks/geodesics/distortion/"
                 "pointfield/report/all/concord/certify) or --selftest")
    if args.cmd == "certify":
        default_root = os.path.join(config.BASE_DIR, "outputs_synthetic",
                                    "geodesics_battery")
        write_marker = (os.path.realpath(args.out_root)
                        == os.path.realpath(default_root))
        n_fail = run_battery("full", args.out_root, seed=args.seed,
                             write_marker=write_marker)
        sys.exit(0 if n_fail == 0 else 1)
    if args.cmd == "landmarks":
        stage_landmarks(args)
    elif args.cmd == "geodesics":
        stage_geodesics(args)
    elif args.cmd == "distortion":
        stage_distortion(args)
    elif args.cmd == "pointfield":
        stage_pointfield(args)
    elif args.cmd == "report":
        stage_report(args)
    elif args.cmd == "all":
        stage_landmarks(args)
        stage_geodesics(args)
        stage_distortion(args)
        stage_pointfield(args)
        stage_report(args)
    elif args.cmd == "concord":
        run_concord(args)


if __name__ == "__main__":
    main()

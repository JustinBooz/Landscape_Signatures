"""
Step 03b: Non-linear Dimensionality Reduction (UMAP + PaCMAP)
=============================================================
Parallel comparison branch to the linear PCA step. Reduces the embeddings with
UMAP and PaCMAP at several candidate dimensions, then picks the smallest dimension
per method that preserves kNN structure (the same neighbor-preservation logic the
PCA step uses).

GENUINE NON-LINEARITY (audit 2026-05-31): UMAP/PaCMAP must operate on input that
still contains the non-linear manifold structure — if they are fed an aggressive
linear PCA, the composition is dominated by the linear front-end and the
"non-linear" tag is misleading (and it shares that front-end with the pca* tags it
is compared against). So:
  * The default input is the RAW normed embeddings (``native{EMBEDDING_DIM}``) when
    that is tractable (e.g. the 1280-D ViT-H/16+ backbone) — truly non-linear, no
    linear bottleneck.
  * For very high-D backbones (4096-D), the convenience path uses a HIGH-variance
    PCA (pca1024) as a mild whitening step (standard practice); run() warns when the
    input PCA dim is small relative to EMBEDDING_DIM, since that risks linearizing
    away the structure the method is meant to capture.
  * s07f reports a "non-linear gain" (recall / alignment of umapD,pacmapD vs the
    linear pcaD at the SAME output dim) so the non-linear contribution is verified,
    not assumed.

GENUINELY RAW, FULL-DATA UMAP via PRECOMPUTED kNN (``--precomputed-knn``, 2026-06-06):
the earlier "raw UMAP on 4096-D is impractical" framing was overstated. UMAP only
uses the embedding through its kNN graph, and s04 ALREADY built that graph on the raw
native tag (``neighbors_k*_{native...}.npy`` + IP-similarity ``distances_*``). So this
mode feeds the raw-derived kNN straight into umap-learn's low-level
``fuzzy_simplicial_set`` -> ``simplicial_set_embedding``: the 7.2M x 4096 matrix is
NEVER materialized (no 118 GB float32 OOM), there is NO subsample fit, and the result
is genuinely raw-fed (the neighbor structure came from the full-dim space). It is the
defensible nonlinear baseline — no PCA front-end at all. UMAP only (PaCMAP re-derives
its own Annoy pairs and has no clean precomputed path here); ``init='random'`` by
default (high-D output; the downstream re-kNN->SNN->Leiden needs only local structure,
and random avoids a 7.2M-node spectral eigensolve); ``parallel=False`` keeps it
seed-deterministic (``--umap-parallel`` trades reproducibility for a large speedup).
IP similarities are converted to unit-sphere Euclidean distances (d = sqrt(2-2*sim)).
Outputs: reduced_{method}{dim}.mmap (+ shape json), dr_neighbor_preservation.csv,
         dr_selected_{method}.txt   (all under the active variant's OUTPUT_DIR)

The downstream stages (s04 kNN -> s05 graph -> s06 leiden -> validation) run on
each selected tag exactly as they do for PCA, via the reduction-tag paths in
config.py.

Variant-aware: respects LANDSCAPE_VARIANT (7b | vith16plus).
"""

import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s03b_nonlinear_dr")

DEFAULT_METHODS = ["umap", "pacmap"]
DEFAULT_DIMS = [64, 128, 256]
RECALL_K_VALUES = [10, 50, 100]
SELECT_RECALL_K = 50
DIAG_SAMPLE = 100_000


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _load_input(input_tag, limit=None):
    """Load the reduced input embeddings.

    For a `native{D}` tag (raw embeddings, e.g. 7.2M x 4096 fp16 = 59 GB) return
    the memmap WITHOUT materializing it: a full float32 copy would be 118 GB (OOM),
    and `_fit_umap`/`_fit_pacmap` already slice + cast only the fit-sample and the
    transform batches. Uses `config.load_reduced`, which reads the correct dtype
    from the shape sidecar (native=float16) — the old hardcoded float32 both
    OOM'd and mis-read the fp16 bytes. PCA tags (small) materialize float32 as before."""
    mm = config.load_reduced(input_tag, mode="r")
    n = mm.shape[0] if limit is None else min(limit, mm.shape[0])
    if input_tag.startswith("native"):
        logger.info(f"Loading input {input_tag}: {n:,} x {mm.shape[1]} as {mm.dtype} "
                    f"memmap (streamed sample+batch cast; no full materialize)")
        return mm[:n] if limit else mm
    logger.info(f"Loading input {input_tag}: {n:,} x {mm.shape[1]} (limit={limit})")
    X = np.array(mm[:n], dtype=np.float32)
    del mm
    return X


def _write_reduced(tag, emb):
    """Write a reduced embedding array to a float32 memmap + shape sidecar."""
    path = config.reduced_embeddings_path(tag)
    shape_path = config.reduced_shape_path(tag)
    tmp = path + ".tmp"
    out = np.memmap(tmp, dtype="float32", mode="w+", shape=emb.shape)
    out[:] = emb.astype(np.float32, copy=False)
    out.flush()
    del out
    os.rename(tmp, path)
    with open(shape_path, "w") as f:
        json.dump({"shape": list(emb.shape), "dtype": "float32",
                   "complete": True, "method_tag": tag}, f)
    logger.info(f"  wrote {path}  shape={emb.shape}")


def _already_done(tag, expected_rows):
    sp = config.reduced_shape_path(tag)
    if not (os.path.exists(config.reduced_embeddings_path(tag)) and os.path.exists(sp)):
        return False
    try:
        meta = json.load(open(sp))
        return meta.get("complete") and meta["shape"][0] == expected_rows
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Reducers
# ---------------------------------------------------------------------------
def _fit_umap(X, dim, n_neighbors, metric, seed, sample_fit=None, batch=500_000):
    """GPU UMAP via cuML when available (rapids env), else CPU umap-learn.

    For large inputs (e.g. 7.2M x pca1024 = 29.5 GB > VRAM), fit on a random
    sample then transform all rows in batches, so the high-dim input never has
    to reside entirely in VRAM (avoids UVM page-fault thrashing / OOM). Uses the
    scalable nn-descent kNN builder when the cuML build supports it."""
    try:
        from cuml.manifold import UMAP as cuUMAP
    except ImportError:
        cuUMAP = None

    if cuUMAP is not None:
        try:
            import rmm
            rmm.reinitialize(managed_memory=True)
            logger.info("  Initialized RAPIDS Memory Manager (RMM) with Unified Managed Memory")
        except Exception as e:
            logger.warning(f"  Failed to initialize RMM managed memory: {e}")

        n = X.shape[0]
        def _mk():
            for kw in (dict(build_algo="nn_descent"), dict()):
                try:
                    return cuUMAP(n_components=dim, n_neighbors=n_neighbors,
                                  metric=metric, min_dist=0.0, random_state=seed, **kw)
                except TypeError:
                    continue
            return cuUMAP(n_components=dim, n_neighbors=n_neighbors,
                          min_dist=0.0, random_state=seed)

        if sample_fit and sample_fit < n:
            rng = np.random.RandomState(seed)
            idx = np.sort(rng.choice(n, sample_fit, replace=False))
            logger.info(f"  cuML GPU UMAP -> {dim}D: fit on {sample_fit:,} sample, "
                        f"transform all {n:,} in batches of {batch:,}")
            reducer = _mk()
            reducer.fit(np.ascontiguousarray(X[idx], dtype=np.float32))
            out = np.empty((n, dim), dtype=np.float32)
            for s in range(0, n, batch):
                e = min(s + batch, n)
                emb = reducer.transform(np.ascontiguousarray(X[s:e], dtype=np.float32))
                out[s:e] = emb.get() if hasattr(emb, "get") else np.asarray(emb)
                if (s // batch) % 4 == 0:
                    logger.info(f"    umap transform {e:,}/{n:,}")
            return out

        logger.info(f"  cuML GPU UMAP -> {dim}D fit_transform all {n:,} "
                    f"(n_neighbors={n_neighbors}, metric={metric})")
        reducer = _mk()
        emb = reducer.fit_transform(X)
        emb = emb.get() if hasattr(emb, "get") else np.asarray(emb)
        return np.ascontiguousarray(emb, dtype=np.float32)

    import umap
    logger.info(f"  CPU UMAP fit_transform -> {dim}D "
                f"(n_neighbors={n_neighbors}, metric={metric})")
    reducer = umap.UMAP(
        n_components=dim, n_neighbors=n_neighbors, metric=metric,
        min_dist=0.0, random_state=seed, low_memory=True, verbose=True,
    )
    return reducer.fit_transform(X)


def _fit_pacmap(X, dim, n_neighbors, sample_fit, seed, batch=200_000):
    import pacmap  # lazy: only needed for this branch
    n = X.shape[0]
    logger.info(f"  PaCMAP -> {dim}D (n_neighbors={n_neighbors}, "
                f"sample_fit={sample_fit})")
    reducer = pacmap.PaCMAP(n_components=dim, n_neighbors=n_neighbors,
                            random_state=seed, save_tree=True, apply_pca=False)
    if sample_fit and sample_fit < n:
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(n, sample_fit, replace=False))
        logger.info(f"    fitting on {sample_fit:,} sample, transforming all {n:,}")
        reducer.fit(X[idx].astype(np.float32))
        out = np.empty((n, dim), dtype=np.float32)
        # the fitted sample rows come back from .transform too (basis=None uses fit data)
        for s in range(0, n, batch):
            e = min(s + batch, n)
            out[s:e] = reducer.transform(X[s:e].astype(np.float32), basis=X[idx].astype(np.float32))
            if (s // batch) % 5 == 0:
                logger.info(f"    pacmap transform {e:,}/{n:,}")
        return out
    return reducer.fit_transform(X.astype(np.float32))


# ---------------------------------------------------------------------------
# Precomputed-kNN UMAP (genuinely raw, full-data — see module docstring)
# ---------------------------------------------------------------------------
def _sphere_dist_from_ip(sims):
    """FAISS inner-product similarity on L2-normed vectors -> Euclidean distance on
    the unit sphere: d = sqrt(2 - 2*sim). Clips sim to [-1,1] (fp rounding lets the
    self-similarity drift just past 1.0) and floors d^2 at 0."""
    d2 = 2.0 - 2.0 * np.clip(sims.astype(np.float32), -1.0, 1.0)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2, dtype=np.float32)


def _pick_knn_k(input_tag, n_neighbors):
    """Smallest s04 k-file for `input_tag` with k >= n_neighbors (else the largest
    available). Raises if no kNN exists for the tag (run s04 on the raw tag first)."""
    avail = [k for k in config.KNN_K_VALUES
             if os.path.exists(config.knn_neighbors_path_tag(input_tag, k))
             and os.path.exists(config.knn_distances_path_tag(input_tag, k))]
    if not avail:
        raise FileNotFoundError(
            f"--precomputed-knn: no s04 kNN files for raw tag '{input_tag}' "
            f"(need neighbors_k*_{input_tag}.npy + distances_k*_{input_tag}.npy). "
            f"Run s04 on the raw tag first.")
    ge = sorted(k for k in avail if k >= n_neighbors)
    return ge[0] if ge else max(avail)


def _load_precomputed_knn(input_tag, n_neighbors):
    """Load the s04 raw-embedding kNN (neighbor ids + IP similarities), slice to
    n_neighbors columns (self stays at col 0 — umap's convention), and convert the
    similarities to unit-sphere Euclidean distances. Returns (knn_indices int32,
    knn_dists float32), both C-contiguous (N, n_neighbors). The N x EMBEDDING_DIM
    matrix is never touched — only the (N x k) kNN arrays."""
    k = _pick_knn_k(input_tag, n_neighbors)
    logger.info(f"  precomputed kNN: k={k} files for raw '{input_tag}', "
                f"slice to n_neighbors={n_neighbors} (self at col 0)")
    nb = np.load(config.knn_neighbors_path_tag(input_tag, k), mmap_mode="r")
    ds = np.load(config.knn_distances_path_tag(input_tag, k), mmap_mode="r")
    if nb.shape[1] < n_neighbors:
        raise ValueError(f"kNN k={nb.shape[1]} < n_neighbors={n_neighbors}")
    ki = np.ascontiguousarray(nb[:, :n_neighbors].astype(np.int32))
    kd = np.ascontiguousarray(_sphere_dist_from_ip(np.asarray(ds[:, :n_neighbors])))
    # self should sit at col 0 (dist 0) so smooth_knn_dist estimates rho correctly
    m = min(200_000, ki.shape[0])
    self_frac = float(np.mean(ki[:m, 0] == np.arange(m, dtype=np.int32)))
    if self_frac < 0.99:
        logger.warning(f"  precomputed kNN col-0 self-fraction {self_frac:.3f} < 0.99 "
                       f"— s04 may not place self first; umap rho may shift slightly.")
    logger.info(f"  precomputed kNN loaded: indices {ki.shape} {ki.dtype}, "
                f"dists range [{float(kd.min()):.3f}, {float(kd.max()):.3f}]")
    return ki, kd


def _fit_umap_precomputed(n, knn_indices, knn_dists, dim, n_neighbors, metric,
                          seed, n_epochs=200, init="random", parallel=False):
    """Full-data UMAP from a PRECOMPUTED raw-embedding kNN graph (module docstring).

    Feeds the s04 raw-native kNN straight into umap-learn's low-level
    fuzzy_simplicial_set -> simplicial_set_embedding, so the EMBEDDING_DIM matrix is
    never materialized, there is no subsample fit, and the layout is genuinely
    raw-derived. CPU (numba); GPU is possible via cuML precomputed_knn but not wired."""
    from umap.umap_ import (fuzzy_simplicial_set, simplicial_set_embedding,
                            find_ab_params)
    from sklearn.utils import check_random_state
    logger.info(f"  UMAP(precomputed kNN) -> {dim}D: fuzzy simplicial set "
                f"(N={n:,}, n_neighbors={n_neighbors}, metric={metric})")
    placeholder = np.zeros((n, 1), dtype=np.float32)  # X used only for X.shape[0]
    graph = fuzzy_simplicial_set(
        placeholder, n_neighbors=n_neighbors, random_state=check_random_state(seed),
        metric=metric, knn_indices=knn_indices, knn_dists=knn_dists, verbose=True)[0]
    a, b = find_ab_params(spread=1.0, min_dist=0.0)
    logger.info(f"  UMAP(precomputed kNN) -> {dim}D: optimize layout "
                f"(n_epochs={n_epochs}, init={init}, parallel={parallel}, "
                f"a={a:.3f}, b={b:.3f})")
    emb = simplicial_set_embedding(
        data=placeholder, graph=graph, n_components=dim, initial_alpha=1.0,
        a=a, b=b, gamma=1.0, negative_sample_rate=5, n_epochs=n_epochs, init=init,
        random_state=check_random_state(seed), metric=metric, metric_kwds={},
        densmap=False, densmap_kwds={}, output_dens=False, parallel=parallel,
        verbose=True)
    emb = emb[0] if isinstance(emb, tuple) else emb
    return np.ascontiguousarray(emb, dtype=np.float32)


# ---------------------------------------------------------------------------
# Neighbor-preservation diagnostic (vs ORIGINAL embedding space)
# ---------------------------------------------------------------------------
def _exact_knn(vectors, k, normalize):
    import faiss
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    if normalize:
        faiss.normalize_L2(v)
        idx = faiss.IndexFlatIP(v.shape[1])
    else:
        idx = faiss.IndexFlatL2(v.shape[1])
    idx.add(v)
    _, nbr = idx.search(v, k + 1)
    return nbr[:, 1:]  # drop self


def _exact_knn_query(pool_vecs, query_vecs, k, normalize):
    """Exact top-k of query_vecs against pool_vecs (drops self at col 0)."""
    import faiss
    v = np.ascontiguousarray(pool_vecs, dtype=np.float32)
    q = np.ascontiguousarray(query_vecs, dtype=np.float32)
    if normalize:
        faiss.normalize_L2(v); faiss.normalize_L2(q)
        idx = faiss.IndexFlatIP(v.shape[1])
    else:
        idx = faiss.IndexFlatL2(v.shape[1])
    idx.add(v)
    _, nbr = idx.search(q, k + 1)
    return nbr[:, 1:]


def _neighbor_preservation(pool_idx, query_pos, reduced_tags):
    """Recall of each reduced space's kNN vs the original normed space.

    Audit 2026-05-31 (items 7/8): ground-truth neighbors come from a large POOL
    (so they approximate the global kNN, not a sparse within-sample kNN), and
    EVERY space is normalized before inner-product search to match the production
    kNN (s04 L2-normalizes all reduction tags, including UMAP/PaCMAP, before IP).
    Comparing a cosine truth to an un-normalized-L2 reduced space previously
    conflated the metric change with the DR change.
    """
    import pandas as pd
    kmax = max(RECALL_K_VALUES)
    orig = config.load_memmap(config.normed_embeddings_path(),
                              config.normed_embeddings_shape_path(),
                              dtype=config.EMBEDDING_DTYPE_STORAGE, mode="r")
    orig_pool = np.array(orig[pool_idx], dtype=np.float32)
    del orig
    truth = _exact_knn_query(orig_pool, orig_pool[query_pos], kmax, normalize=True)
    del orig_pool

    rows = []
    n_query = len(query_pos)
    for tag in reduced_tags:
        red = config.load_memmap(config.reduced_embeddings_path(tag),
                                 config.reduced_shape_path(tag),
                                 dtype="float32", mode="r")
        red_pool = np.array(red[pool_idx], dtype=np.float32)
        del red
        approx = _exact_knn_query(red_pool, red_pool[query_pos], kmax, normalize=True)
        del red_pool
        for k in RECALL_K_VALUES:
            ov = np.array([len(set(truth[i, :k]) & set(approx[i, :k])) / k
                           for i in range(n_query)])
            rows.append({"reduction": tag,
                         "pca_dim": int("".join(filter(str.isdigit, tag)) or 0),
                         "k": k, "mean_recall": float(ov.mean()),
                         "median_recall": float(np.median(ov)),
                         "p10_recall": float(np.percentile(ov, 10)),
                         "n_pool": int(len(pool_idx)), "n_query": int(n_query)})
            logger.info(f"    {tag} recall@{k}: mean={ov.mean():.4f}")
    df = pd.DataFrame(rows)
    out = config.dr_neighbor_preservation_path()
    if os.path.exists(out):
        old = pd.read_csv(out)
        old = old[~old["reduction"].isin(df["reduction"].unique())]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    logger.info(f"  neighbor preservation -> {out}")
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _full_rows():
    import json
    with open(config.normed_embeddings_shape_path()) as f:
        return int(json.load(f)["shape"][0])


def run(methods, dims, input_tag, n_neighbors, metric, seed,
        pacmap_sample_fit, limit, recall_threshold, stage="both",
        umap_sample_fit=None, precomputed_knn=False, umap_epochs=200,
        umap_init="random", umap_parallel=False):
    logger.info("=" * 60)
    logger.info(f"STEP 3b: Non-linear DR  (variant={config.VARIANT}, stage={stage})")
    logger.info("=" * 60)
    t0 = time.time()

    # Genuinely-raw, full-data UMAP from the s04 kNN (no PCA front-end, no subsample,
    # no EMBEDDING_DIM materialize). UMAP only; forces the raw native input tag.
    if precomputed_knn:
        if limit:
            raise SystemExit("--precomputed-knn uses the full-data s04 kNN; "
                             "--limit is not supported.")
        if not input_tag.startswith("native"):
            raise SystemExit("--precomputed-knn requires the RAW native tag as input; "
                             f"got '{input_tag}'.")
        logger.info(f"  PRECOMPUTED-kNN raw mode: full-data UMAP from the s04 kNN of "
                    f"'{input_tag}' — genuinely raw-fed, no subsample, no "
                    f"{config.EMBEDDING_DIM}-D materialize.")

    # Verify the input preserves non-linear structure (audit 2026-05-31).
    in_dim = None
    if input_tag.startswith("native"):
        logger.info(f"  Non-linearity: input is RAW embeddings ({input_tag}) — "
                    f"UMAP/PaCMAP are genuinely non-linear here (no linear bottleneck).")
    else:
        try:
            in_dim = int("".join(filter(str.isdigit, input_tag)) or 0)
        except ValueError:
            in_dim = 0
        if in_dim and in_dim < 0.5 * config.EMBEDDING_DIM:
            logger.warning(
                f"  Non-linearity risk: input '{input_tag}' ({in_dim}D) is an "
                f"aggressive linear reduction of {config.EMBEDDING_DIM}D — the "
                f"non-linear methods may be dominated by this PCA front-end. Prefer "
                f"native{config.EMBEDDING_DIM} (raw) or a high PCA (pca1024). "
                f"s07f reports the verified non-linear gain vs same-dim PCA.")

    do_fit = stage in ("produce", "both")
    # precomputed-knn never loads the embedding matrix — only the s04 kNN arrays.
    X = _load_input(input_tag, limit=limit) if (do_fit and not precomputed_knn) else None
    n = X.shape[0] if X is not None else (limit or _full_rows())
    suffix = f"_test{limit}" if limit else ""

    knn_ix = knn_d = None
    if precomputed_knn and do_fit and "umap" in methods:
        knn_ix, knn_d = _load_precomputed_knn(input_tag, n_neighbors)

    produced = {}  # method -> list of (dim, tag) that exist on disk
    for method in methods:
        produced[method] = []
        for dim in dims:
            tag = f"{method}{dim}{suffix}"
            if _already_done(tag, n):
                logger.info(f"[CHECKPOINT] {tag} exists, skipping fit")
                produced[method].append((dim, tag))
                continue
            if not do_fit:
                logger.info(f"[select] {tag} not produced yet, skipping")
                continue
            if precomputed_knn and method == "pacmap":
                logger.warning("  --precomputed-knn has no PaCMAP path (PaCMAP re-derives "
                               "its own Annoy pairs) — skipping pacmap. Run it separately "
                               "(sample-fit) if a PaCMAP baseline is needed.")
                continue
            logger.info(f"\n--- {method} dim={dim} (tag={tag}) ---")
            ts = time.time()
            if method == "umap":
                if precomputed_knn:
                    emb = _fit_umap_precomputed(n, knn_ix, knn_d, dim, n_neighbors,
                                                metric, seed, n_epochs=umap_epochs,
                                                init=umap_init, parallel=umap_parallel)
                else:
                    emb = _fit_umap(X, dim, n_neighbors, metric, seed,
                                    sample_fit=umap_sample_fit)
            elif method == "pacmap":
                emb = _fit_pacmap(X, dim, n_neighbors, pacmap_sample_fit, seed)
            else:
                raise ValueError(f"unknown method {method}")
            _write_reduced(tag, emb)
            del emb
            produced[method].append((dim, tag))
            logger.info(f"  {tag} done in {(time.time()-ts)/60:.1f} min")

    if stage == "produce":
        logger.info(f"\nStep 3b produce-only complete in {(time.time()-t0)/60:.1f} min")
        return

    # ---- diagnostics + selection (stage in select/both) ----
    # Pool-based ground truth (audit items 7/8): true-kNN drawn from a large pool,
    # queries a subset of it. Pool defaults to config.PCA_NEIGHBOR_POOL_SIZE.
    rng = np.random.RandomState(config.RANDOM_STATE)
    n_pool = min(getattr(config, "PCA_NEIGHBOR_POOL_SIZE", 1_000_000), n)
    n_query = min(DIAG_SAMPLE, n_pool)
    pool_idx = np.sort(rng.choice(n, n_pool, replace=False))
    query_pos = np.sort(rng.choice(n_pool, n_query, replace=False))
    all_tags = [tag for m in methods for (_, tag) in produced[m]]
    if not all_tags:
        logger.warning("no produced tags to evaluate; nothing to select")
        return
    df = _neighbor_preservation(pool_idx, query_pos, all_tags)

    for method in methods:
        best = None
        for dim, tag in sorted(produced[method]):
            r = df[(df["reduction"] == tag) & (df["k"] == SELECT_RECALL_K)]
            if not r.empty and float(r["mean_recall"].iloc[0]) >= recall_threshold:
                best = dim
                break
        if best is None and produced[method]:
            best = max(d for d, _ in produced[method])
        if best is not None and not limit:
            with open(config.dr_selected_path(method), "w") as f:
                f.write(str(best))
            logger.info(f"selected {method}{best} -> {config.dr_selected_path(method)}")

    logger.info(f"\nStep 3b complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--dims", nargs="+", type=int, default=DEFAULT_DIMS)
    ap.add_argument("--input-tag", default=None,
                    help="input reduction tag. Default: native{EMBEDDING_DIM} (raw, "
                         "genuinely non-linear) when EMBEDDING_DIM<=1536, else pca1024 "
                         "if present, else the selected PCA dim.")
    ap.add_argument("--from-raw", action="store_true",
                    help="force the raw embeddings (native{EMBEDDING_DIM}) as input")
    ap.add_argument("--n-neighbors", type=int, default=30)
    ap.add_argument("--metric", default="euclidean")
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--pacmap-sample-fit", type=int, default=1_500_000,
                    help="rows to fit PaCMAP on before transforming all (0 = fit on all)")
    ap.add_argument("--umap-sample-fit", type=int, default=2_000_000,
                    help="rows to fit cuML UMAP on before transforming all in batches "
                         "(0 = fit_transform on all; needed for pca1024-on-7.2M vs 32GB VRAM)")
    ap.add_argument("--limit", type=int, default=0,
                    help="process only first N rows into *_test{N} tags (validation)")
    ap.add_argument("--recall-threshold", type=float, default=config.PCA_RECALL_THRESHOLD)
    ap.add_argument("--stage", choices=["produce", "select", "both"], default="both",
                    help="produce=fit+write only; select=diagnostic+selection only")
    ap.add_argument("--precomputed-knn", action="store_true",
                    help="GENUINELY RAW full-data UMAP: build the fuzzy graph from the s04 "
                         "kNN of the raw native tag — no PCA front-end, no subsample, no "
                         "EMBEDDING_DIM materialize. UMAP only; forces input=native{EMBEDDING_DIM}.")
    ap.add_argument("--umap-epochs", type=int, default=200,
                    help="SGD epochs for the precomputed-kNN UMAP layout (default 200).")
    ap.add_argument("--umap-init", default="random", choices=["random", "spectral"],
                    help="init for precomputed-kNN UMAP (default random; spectral needs the "
                         "embedding coords + a 7.2M-node eigensolve, so only for low-D viz).")
    ap.add_argument("--umap-parallel", action="store_true",
                    help="precomputed-kNN layout: numba-prange parallel opt — big speedup but "
                         "NOT seed-reproducible (default off keeps the run deterministic).")
    args = ap.parse_args()

    def _default_input():
        # Prefer raw (genuinely non-linear) when tractable; else a high-variance
        # PCA to avoid linearizing the structure UMAP/PaCMAP should capture.
        if config.EMBEDDING_DIM <= 1536:
            return f"native{config.EMBEDDING_DIM}"
        if os.path.exists(config.reduced_shape_path("pca1024")):
            return "pca1024"
        return f"pca{config.get_selected_pca_dim()}"

    methods = args.methods
    if args.precomputed_knn:
        input_tag = f"native{config.EMBEDDING_DIM}"
        if methods == DEFAULT_METHODS:  # user didn't override -> UMAP only (no pacmap path)
            methods = ["umap"]
    elif args.from_raw:
        input_tag = f"native{config.EMBEDDING_DIM}"
    else:
        if args.input_tag is None and config.VARIANT.endswith("_v2"):
            # v2 GUARD (WSF_READINESS minors: s03b default-input foot-gun): the
            # implicit default silently picks a PCA front-end for high-D
            # backbones — under v2 (where PCA is a demoted diagnostic and may
            # not even exist on disk) the input must be an explicit choice.
            raise SystemExit(
                f"s03b under LANDSCAPE_VARIANT={config.VARIANT!r} requires an "
                f"explicit input: pass --input-tag, --from-raw, or "
                f"--precomputed-knn (the defensible full-data raw route). The "
                f"implicit default would silently select a PCA front-end.")
        input_tag = args.input_tag or _default_input()
    run(methods=methods, dims=args.dims, input_tag=input_tag,
        n_neighbors=args.n_neighbors, metric=args.metric, seed=args.seed,
        pacmap_sample_fit=(args.pacmap_sample_fit or None),
        limit=(args.limit or None), recall_threshold=args.recall_threshold,
        stage=args.stage, umap_sample_fit=(args.umap_sample_fit or None),
        precomputed_knn=args.precomputed_knn, umap_epochs=args.umap_epochs,
        umap_init=args.umap_init, umap_parallel=args.umap_parallel)

"""
Step 09b: FINCH comparator  (FULL-DATA, no microclusters)
=========================================================
FINCH (First Integer Neighbor Clustering Hierarchy, Sarfraz et al. 2019) as a
parameter-free hierarchical comparator for the reference Leiden partition — run on
ALL corpus points (7.2M at v1, ~13.8M at v2 M3), NOT on coarsened microcluster
centroids.

FINCH builds a partition from the first-nearest-neighbor relation: points i and j
are linked if j = κ(i), or i = κ(j), or κ(i) = κ(j) (shared first neighbor); the
connected components are the first partition. Each next level applies the same rule
to the current clusters' centroids, merging them — a parameter-free hierarchy of
partitions with geometrically decreasing cluster counts.

This native implementation reuses the s04 kNN (κ = each point's first non-self
neighbor) and computes the linkage with **connected-components over an O(n)-edge
graph** (a star per shared-κ group instead of an O(m²) clique), so the shared-
neighbor rule scales to 7.2M with no hub blow-up. Centroids at each level are
accumulated by streaming scatter-add (never materialized in full). NO subsample, NO
PCA, NO microcluster coarsening — consistent with the full-data canonical principle.

Outputs:
  - finch_labels.parquet   (global_index + finch_level{L}_label per hierarchy level)
  - finch_vs_leiden.csv    (per-level ARI/NMI vs the reference Leiden partition)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from s09_hdbscan_aux import _best_available_k

logger = config.setup_logging("s09b_aux_comparators")

CHUNK = 200_000
MIN_CLUSTERS = 2          # stop the hierarchy when a level reaches this few clusters
MAX_LEVELS = 12


def _first_neighbor_full(tag):
    """κ(i) = first NON-self s04 neighbor of every point i (full 7.2M)."""
    k = _best_available_k(tag)
    if k is None:
        raise FileNotFoundError(
            f"s09b FINCH needs the s04 kNN for tag '{tag}' — run step 4 first. "
            f"It is FULL-DATA and never falls back to microclusters/PCA.")
    nbr = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r")   # (n, k)
    n = nbr.shape[0]
    kappa = np.empty(n, dtype=np.int64)
    rows = np.arange(n)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        block = np.asarray(nbr[s:e])
        self_id = rows[s:e][:, None]
        valid = (block != self_id) & (block >= 0)              # first non-self, valid id
        first = np.argmax(valid, axis=1)
        kappa[s:e] = block[np.arange(e - s), first]
    return kappa, n


def _components_finch(kappa, n):
    """Connected components of the FINCH linkage (i~κ(i), plus a star per shared-κ
    group so points with the same first neighbor are linked) — O(n) edges."""
    idx = np.arange(n)
    order = np.argsort(kappa, kind="stable")
    ks = kappa[order]
    grp_start = np.concatenate(([True], ks[1:] != ks[:-1]))
    reps = np.empty(n, dtype=np.int64)
    reps[order] = order[np.maximum.accumulate(np.where(grp_start, np.arange(n), 0))]
    rows = np.concatenate([idx, idx])
    cols = np.concatenate([kappa, reps])
    A = sp.csr_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    return ncomp, labels.astype(np.int64)


def _centroids_streamed(red, labels, n_clusters):
    """L2-normed centroid per cluster via streaming scatter-add (no full matrix).
    float32 accumulator so a large first-level partition (up to ~millions of
    clusters x d) stays memory-bounded — never materializes the 7.2M x d matrix."""
    n, d = red.shape
    need_gb = n_clusters * d * 4 / 1e9
    logger.info(f"    accumulating {n_clusters:,} centroids "
                f"({need_gb:.1f} GB float32)...")
    # DISK-BACKED accumulator above FINCH_CENTROID_MMAP_GB (default 20 GB):
    # at v2 scale level-1 has 4.2M clusters => a 69 GB in-RAM accumulator that
    # OOM-killed the step twice. A float32 memmap on NVMe is byte-identical
    # arithmetic (same dtype, same scatter-add) and bounded by disk, not RAM
    # (2026-08-26). Set FINCH_CENTROID_MMAP_GB=1e9 to force the RAM path.
    mmap_gb = float(os.environ.get("FINCH_CENTROID_MMAP_GB", "20"))
    _tmp = None
    if need_gb > mmap_gb:
        _tmp = os.path.join(config.OUTPUT_DIR, "_finch_centroids.tmp.f32")
        logger.info(f"    -> disk-backed accumulator at {_tmp}")
        S = np.memmap(_tmp, dtype=np.float32, mode="w+",
                      shape=(n_clusters, d))
        S[:] = 0
    else:
        S = np.zeros((n_clusters, d), dtype=np.float32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        X = np.asarray(red[s:e], dtype=np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        np.add.at(S, labels[s:e], X)
    # row-block normalize (a whole-array norm on a 69 GB memmap would pull it
    # all into page cache at once)
    for s in range(0, n_clusters, 200_000):
        e = min(s + 200_000, n_clusters)
        blk = np.asarray(S[s:e], dtype=np.float32)
        blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-12)
        S[s:e] = blk
    if _tmp is not None:
        S.flush()
        # Hand back a READ-ONLY memmap on the scratch file — NOT an in-RAM
        # copy: `np.array(S, copy=True)` here pulled the whole 69 GB accumulator
        # into host memory right after the disk-backed pass had avoided exactly
        # that (2026-09-02). The caller consumes C chunk-wise (IVF add/search)
        # and must call `_drop_scratch()` when done so the scratch file is
        # deleted (leaving it behind cost 91 GB of root across two backbones,
        # 2026-09-01).
        del S
        return np.memmap(_tmp, dtype=np.float32, mode="r", shape=(n_clusters, d))
    return S


def _drop_scratch(C):
    """Delete the disk-backed centroid scratch file behind a memmap (no-op for arrays)."""
    fn = getattr(C, "filename", None)
    if fn:
        try:
            os.unlink(fn)
        except OSError:
            pass


def _first_neighbor_ivf(C, nlist=4096, nprobe=64, train_n=262144):
    """Approximate first-neighbor over a huge centroid set via CPU
    IVF-ScalarQuantizer(fp16): index ~m*d*2 bytes RAM (34.5 GB at v2's 4.2M
    level-1 centroids), chunked add/search so a disk-backed memmap input is
    never materialized. Centroids are L2-normed, so inner product = cosine.
    APPROXIMATE (nlist/nprobe logged) — FINCH is a secondary comparator and
    the approximation is part of its recorded provenance."""
    import faiss
    m, d = C.shape
    logger.info(f"    approx 1-NN: IVF-SQfp16 over {m:,} x {d} "
                f"(nlist={nlist}, nprobe={nprobe}) — APPROXIMATE, recorded")
    quant = faiss.IndexFlatIP(d)
    # QT_8bit (2026-08-27): the fp16 index (34.5 GB at v2) THRASHED under the
    # cgroup cache throttle — 435 GB re-read from disk with the 1-NN counter
    # frozen. 8-bit halves the codes to ~17 GB so the whole working set stays
    # resident, and halves scan bandwidth. Top-1 neighbor ranking on 4096-d
    # L2-normed vectors is robust to 8-bit SQ; APPROXIMATE + quantized is
    # recorded provenance for this SECONDARY comparator. FINCH_IVF_QT=fp16
    # restores the wider codes.
    qt = (faiss.ScalarQuantizer.QT_fp16
          if os.environ.get("FINCH_IVF_QT", "8bit") == "fp16"
          else faiss.ScalarQuantizer.QT_8bit)
    index = faiss.IndexIVFScalarQuantizer(
        quant, d, nlist, qt, faiss.METRIC_INNER_PRODUCT)
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(m, size=min(m, train_n), replace=False))
    index.train(np.asarray(C[sel], dtype=np.float32))
    B = 200_000
    for s0 in range(0, m, B):
        index.add(np.asarray(C[s0:s0 + B], dtype=np.float32))
    index.nprobe = nprobe
    out = np.empty(m, dtype=np.int64)
    for s0 in range(0, m, B):
        e = min(s0 + B, m)
        q = np.asarray(C[s0:e], dtype=np.float32)
        _, I = index.search(q, 2)
        rowids = np.arange(s0, e)
        out[s0:e] = np.where(I[:, 0] != rowids, I[:, 0], I[:, 1])
        logger.info(f"      1-NN {e:,}/{m:,}")
    return out


def _first_neighbor_matrix(C):
    """κ for a centroid matrix (faiss, GPU if available).

    v2 scale hardening (WSF_READINESS §2 core): a fine level-1 partition can
    have millions of centroids — a float32 GPU flat clone (~52 GB at v2) OOMs
    the 32 GB card and formerly halted the WHOLE pipeline via run_pipeline. The
    GPU clone is now fp16 (`useFloat16`, halves VRAM; 1-NN ranking is robust to
    fp16 quantization), queries run CHUNKED (bounds the search temporaries),
    and an over-budget index raises MemoryError CLEANLY — s09b is a
    tolerated-failure lane in run_pipeline, so the canonical chain proceeds.
    CPU fallback is exact but O(m^2 d): capped, FINCH is secondary."""
    import faiss
    m, d = C.shape
    # v2 scale: when m is beyond BOTH the GPU fp16 budget and the exact-CPU
    # cap (4.2M x 4096 = 34.5 GB fp16 > any card; exact CPU is O(m^2 d)),
    # fall through to an APPROXIMATE IVF first-neighbor — admissible for a
    # SECONDARY comparator and recorded in the log (2026-08-26). Also keeps
    # the centroid matrix lazy (it may be a 69 GB disk memmap).
    fp16_gb = m * d * 2 / 1e9
    gpu_budget = float(os.environ.get("FINCH_GPU_BUDGET_GB", "24"))
    cpu_cap = int(os.environ.get("FINCH_CPU_MAX_M", "300000"))
    if m > cpu_cap and (faiss.get_num_gpus() == 0 or fp16_gb > gpu_budget):
        return _first_neighbor_ivf(C)
    Cc = np.ascontiguousarray(C, dtype=np.float32)
    index = faiss.IndexFlatIP(d)
    if faiss.get_num_gpus() > 0:
        budget_gb = float(os.environ.get("FINCH_GPU_BUDGET_GB", "24"))
        need_gb = m * d * 2 / 1e9  # fp16 clone
        if need_gb > budget_gb:
            raise MemoryError(
                f"s09b FINCH: {m:,} centroids x {d} would need ~{need_gb:.0f} GB "
                f"fp16 on GPU (> {budget_gb:.0f} GB budget; FINCH_GPU_BUDGET_GB "
                f"overrides). FINCH is a secondary comparator — failing cleanly "
                f"instead of OOMing the box.")
        co = faiss.GpuClonerOptions()
        co.useFloat16 = True
        index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index, co)
    else:
        cpu_cap = int(os.environ.get("FINCH_CPU_MAX_M", "300000"))
        if m > cpu_cap:
            raise MemoryError(
                f"s09b FINCH: exact CPU 1-NN over {m:,} centroids x {d} is "
                f"O(m^2 d) — infeasible without a GPU (cap {cpu_cap:,}; "
                f"FINCH_CPU_MAX_M overrides). FINCH is a secondary comparator.")
    index.add(Cc)
    out = np.empty(m, dtype=np.int64)
    B = 200_000
    for s in range(0, m, B):
        e = min(s + B, m)
        _, I = index.search(Cc[s:e], 2)      # self + first neighbor
        rowids = np.arange(s, e)
        out[s:e] = np.where(I[:, 0] != rowids, I[:, 0], I[:, 1])
    return out


def run():
    logger.info("=" * 60)
    logger.info("STEP 9b: FINCH comparator (full-data)")
    logger.info("=" * 60)
    t0 = time.time()
    out = config.finch_labels_path()
    tag = config.active_reduction_tag()
    if os.path.exists(out):
        # B3 checkpoint safety: verify the recorded input fingerprint before
        # honoring the whole-step skip (M-ladder swaps inputs at same N/paths).
        fp_sidecar = out + ".inputs.json"
        k_fp = _best_available_k(tag)
        if k_fp is not None:
            import json
            recorded = None
            if os.path.exists(fp_sidecar):
                try:
                    with open(fp_sidecar) as f:
                        recorded = json.load(f).get("input_fingerprint")
                except Exception:
                    recorded = None
            current = config.pt_set_fingerprint(
                [config.knn_neighbors_path_tag(tag, k_fp),
                 config.reduced_embeddings_path(tag)])
            config.check_input_fingerprint(
                recorded, current, f"s09b FINCH labels tag={tag}", log=logger,
                rebuild_hint=f"delete {os.path.basename(out)} (+ .inputs.json)")
        logger.info(f"[CHECKPOINT] FINCH labels exist: {out}")
        return
    red = config.load_reduced(tag, mode="r")
    n = red.shape[0]
    logger.info(f"  tag={tag}, {n:,} points (full-data, no microclusters)")

    # Level 1: first-neighbor connected components over ALL points.
    kappa, _ = _first_neighbor_full(tag)
    ncomp, labels = _components_finch(kappa, n)
    levels = [labels.copy()]
    logger.info(f"  FINCH level 1: {ncomp:,} clusters")

    # MEMORY GUARD: the level-2 merge needs an (ncomp, d) float32 centroid array. If
    # level 1 is so granular that this would blow the RAM budget, bail out CLEANLY
    # (FINCH is a secondary comparator) instead of OOM-ing the box mid-run.
    d = red.shape[1]
    need_gb = ncomp * d * 4 / 1e9
    budget_gb = float(os.environ.get("FINCH_MEM_BUDGET_GB", "60"))
    if need_gb > budget_gb:
        raise MemoryError(
            f"s09b FINCH: level-1 has {ncomp:,} clusters; centroids would need "
            f"{need_gb:.0f} GB (> {budget_gb:.0f} GB budget). Skipping FINCH — it is a "
            f"secondary comparator; raise FINCH_MEM_BUDGET_GB to force it.")

    # Higher levels: merge current clusters via their centroids' first-neighbor graph.
    cur = labels; ncur = ncomp
    for lvl in range(2, MAX_LEVELS + 1):
        if ncur <= MIN_CLUSTERS:
            break
        C = _centroids_streamed(red, cur, ncur)
        kc = _first_neighbor_matrix(C)
        _drop_scratch(C)
        del C
        nmerged, merge = _components_finch(kc, ncur)
        if nmerged >= ncur:                  # no further merging possible
            break
        cur = merge[cur]                     # lift cluster-merge back to points
        ncur = nmerged
        levels.append(cur.copy())
        logger.info(f"  FINCH level {lvl}: {ncur:,} clusters")

    # image_uid (the v2 join key) is carried through when the manifest has it;
    # under *_v2 its absence is a contract violation (B1 schema).
    import pyarrow.parquet as pq
    schema_names = set(pq.read_schema(config.manifest_path()).names)
    id_cols = ["image_id"] + (["image_uid"] if "image_uid" in schema_names else [])
    if config.VARIANT.endswith("_v2") and "image_uid" not in schema_names:
        raise RuntimeError(
            f"s09b: manifest {config.manifest_path()} has no image_uid column "
            f"under v2 variant {config.VARIANT!r} — rebuild it with "
            f"build_corrected_manifest.py.")
    manifest = pd.read_parquet(config.manifest_path(), columns=id_cols)
    df = manifest.copy()
    for i, lab in enumerate(levels, start=1):
        df[f"finch_level{i}_label"] = lab.astype(np.int32)
    df.to_parquet(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    # fingerprint sidecar for the whole-step checkpoint (B3)
    import json
    k_fp = _best_available_k(tag)
    if k_fp is not None:
        with open(out + ".inputs.json.tmp", "w") as f:
            json.dump({"input_fingerprint": config.pt_set_fingerprint(
                           [config.knn_neighbors_path_tag(tag, k_fp),
                            config.reduced_embeddings_path(tag)]),
                       "variant": config.VARIANT, "tag": tag}, f, indent=2)
        os.replace(out + ".inputs.json.tmp", out + ".inputs.json")
    logger.info(f"FINCH labels saved: {out}")

    # Agreement vs the reference Leiden partition.
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if os.path.exists(lp):
        leiden = np.load(lp)
        rows = []
        for i, lab in enumerate(levels, start=1):
            ari = float(adjusted_rand_score(leiden, lab))
            nmi = float(normalized_mutual_info_score(leiden, lab))
            rows.append({"finch_level": i, "n_clusters": int(np.unique(lab).size),
                         "ari_vs_leiden": ari, "nmi_vs_leiden": nmi})
            logger.info(f"  level {i} vs Leiden: ARI={ari:.4f}, NMI={nmi:.4f}, "
                        f"clusters={np.unique(lab).size}")
        pd.DataFrame(rows).to_csv(os.path.join(config.OUTPUT_DIR, "finch_vs_leiden.csv"),
                                  index=False)
    logger.info(f"\nFINCH comparator complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    run()

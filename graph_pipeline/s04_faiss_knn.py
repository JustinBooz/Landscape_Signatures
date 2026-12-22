"""
Step 04: FAISS kNN Search + Recall Diagnostics
================================================
Builds FAISS IVF index on PCA embeddings and searches for k-nearest
neighbors at multiple k values. Uses GPU acceleration.

Outputs:
  - neighbors_k{50,100,200}_pca{dim}.npy
  - distances_k{50,100,200}_pca{dim}.npy
  - faiss_recall_diagnostics.csv
"""

import os
import sys
import json
import time
import gc
import numpy as np
import pandas as pd
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s04_faiss_knn")


def _force_cpu():
    """FAISS_CPU=1 forces the CPU path (synthetic validation / small checks must
    not touch the GPU while production jobs run)."""
    return os.environ.get("FAISS_CPU", "").lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Input-fingerprint plumbing for the FINAL kNN artifacts (review C11):
# the sharded checkpoint's fingerprint is deleted with the checkpoint on
# success, so without a sidecar the final-exists skip paths had no carrier to
# check — a changed mmap under existing .npy sets was silently certified.
# ---------------------------------------------------------------------------
def _knn_meta_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"knn_meta_{tag}.json")


def _knn_input_fp(tag):
    """Fingerprint of s04's INPUT (the reduced/native mmap + its shape sidecar,
    stat-based size/mtime_ns): merely reading the mmap changes neither, so a
    same-data resume can never trip the check. Audit V2-07 / D16."""
    return config.pt_set_fingerprint([
        config.reduced_embeddings_path(tag),
        config.reduced_shape_path(tag),
    ])


def _recorded_knn_fp(tag):
    """Fingerprint recorded next to the final artifacts, or None (legacy —
    v1 artifacts predate the sidecar; check_input_fingerprint then warns)."""
    p = _knn_meta_path(tag)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f).get("input_fingerprint")
    except Exception as e:
        logger.warning(f"  [FINGERPRINT] unreadable {p} ({e}) — treating as "
                       f"legacy (no recorded fingerprint)")
        return None


def _write_knn_meta(tag, input_fp, k_values):
    """Record the input fingerprint alongside the final kNN .npy set (atomic)."""
    p = _knn_meta_path(tag)
    payload = {"tag": tag, "input_fingerprint": input_fp,
               "k_values": sorted(int(k) for k in k_values),
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(p + ".tmp", "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(p + ".tmp", p)


def _check_final_knn_fp(tag, input_fp, k_values):
    """Run the legacy-warn / mismatch-raise check whenever ANY final kNN
    artifact already exists (every final-exists skip branch, review C11)."""
    finals = [k for k in k_values
              if os.path.exists(config.knn_neighbors_path_tag(tag, k))
              and os.path.exists(config.knn_distances_path_tag(tag, k))]
    if finals:
        config.check_input_fingerprint(
            _recorded_knn_fp(tag), input_fp,
            f"s04 final kNN artifacts (k={sorted(finals)}, {tag})", log=logger,
            rebuild_hint=f"neighbors/distances_k*_{tag}.npy + knn_meta_{tag}.json")


def _build_index(data, tag):
    """Build a FAISS IVFFlat index with inner product (cosine on L2-normed)."""
    n, d = data.shape
    # Clamp nlist for small datasets (synthetic validation runs at n~10^4-10^5):
    # FAISS needs >= ~39 training points per centroid. Identical to the sharded
    # path's clamp; a no-op at production scale (7.2M // 39 >> FAISS_NLIST).
    nlist = min(config.FAISS_NLIST, max(1, n // 39))
    logger.info(f"Building FAISS IVFFlat index: {n:,} × {d}D, "
                f"nlist={nlist}")

    # Use GPU if available
    ngpus = 0 if _force_cpu() else faiss.get_num_gpus()
    logger.info(f"  FAISS GPUs available: {ngpus}"
                + (" (FAISS_CPU=1)" if _force_cpu() else ""))

    def _new_cpu_index():
        quantizer = faiss.IndexFlatIP(d)
        return faiss.IndexIVFFlat(quantizer, d, nlist,
                                  faiss.METRIC_INNER_PRODUCT)

    def _train_and_add(idx):
        # Train on a subsample
        train_size = min(n, nlist * 256)
        rng = np.random.RandomState(config.RANDOM_STATE)
        train_idx = rng.choice(n, train_size, replace=False)
        train_data = data[train_idx].copy()
        idx.train(train_data)
        del train_data
        gc.collect()
        logger.info("  Index trained successfully.")

        # Add data in batches
        logger.info(f"  Adding {n:,} vectors to index...")
        add_batch = 500_000
        for start in range(0, n, add_batch):
            end = min(start + add_batch, n)
            idx.add(data[start:end].copy())
            if start > 0:
                logger.info(f"    Added {end:,}/{n:,}")

    index = _new_cpu_index()
    gpu_res = None
    is_gpu = False

    if ngpus > 0:
        logger.info("  Attempting to build and keep index on GPU for massive acceleration...")
        try:
            gpu_res = faiss.StandardGpuResources()
            # Move index to GPU, storing vectors as fp16 to halve VRAM (near-lossless
            # for IVFFlat; lets pca1024 [14.7GB] and native1280 [18.4GB] fit the 32GB
            # card — float32 pca1024 would be 29.5GB and risk OOM).
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            gpu_index = faiss.index_cpu_to_gpu(gpu_res, 0, index, co)
            # Train + add are *both* inside this guard: a mid-add cudaMalloc OOM
            # (e.g. when concurrent GPU jobs eat the VRAM headroom) must fall back
            # to CPU rather than crash the pipeline.
            _train_and_add(gpu_index)
            index = gpu_index
            is_gpu = True
            logger.info("  GPU index built successfully.")
        except Exception as e:
            logger.warning(f"  GPU index build failed ({e}). Falling back to CPU.")
            # Release GPU resources and rebuild from scratch on CPU.
            gpu_res = None
            is_gpu = False
            gc.collect()
            index = _new_cpu_index()

    if not is_gpu:
        faiss.omp_set_num_threads(24)
        _train_and_add(index)
        logger.info("  CPU index built successfully.")

    index.nprobe = config.FAISS_NPROBE
    logger.info(f"  Index ready: ntotal={index.ntotal:,} "
                f"vectors, nprobe={index.nprobe}, is_gpu={is_gpu}")
    return index, gpu_res, is_gpu


def _search_knn(index, data, k, tag, is_gpu=False, input_fp=None):
    """Search for k nearest neighbors. Returns (distances, neighbors)."""
    if config.VARIANT == "vitl_maskaware_regionmean_v2" and tag == "native127":
        return _search_knn_checkpointed(index, data, k, tag, is_gpu, input_fp)
    neighbors_path = config.knn_neighbors_path_tag(tag, k)
    distances_path = config.knn_distances_path_tag(tag, k)

    if os.path.exists(neighbors_path) and os.path.exists(distances_path):
        # Final-exists skip guard (review C11): legacy (no sidecar recorded)
        # warns; recorded-but-mismatched raises — a changed mmap must not be
        # silently certified by stale final artifacts.
        if input_fp is not None:
            config.check_input_fingerprint(
                _recorded_knn_fp(tag), input_fp,
                f"s04 final kNN artifacts (k={k}, {tag})", log=logger,
                rebuild_hint=f"neighbors/distances_k*_{tag}.npy + knn_meta_{tag}.json")
        logger.info(f"  [CHECKPOINT] k={k} already exists")
        return np.load(distances_path), np.load(neighbors_path)

    n = data.shape[0]
    logger.info(f"  Searching k={k} for {n:,} vectors (is_gpu={is_gpu})...")
    t0 = time.time()

    all_distances = np.empty((n, k), dtype=np.float32)
    all_neighbors = np.empty((n, k), dtype=np.int64)

    # Use smaller batch size on GPU to be completely safe against workspace OOM
    search_batch = 5_000 if is_gpu else 50_000
    if not is_gpu:
        faiss.omp_set_num_threads(24)

    for start in range(0, n, search_batch):
        end = min(start + search_batch, n)
        batch = data[start:end].copy()
        D, I = index.search(batch, k)
        all_distances[start:end] = D
        all_neighbors[start:end] = I
        
        # Log progress
        log_freq = 10 if is_gpu else 20
        if (start // search_batch) % log_freq == 0:
            elapsed_so_far = time.time() - t0
            rate = end / elapsed_so_far if elapsed_so_far > 0 else 0
            dev_type = "GPU" if is_gpu else "CPU"
            logger.info(f"    k={k} {dev_type} search: {end:,}/{n:,} "
                        f"({elapsed_so_far:.0f}s, {rate:.0f} vec/s)")

    elapsed = time.time() - t0
    logger.info(f"    k={k} search done in {elapsed:.0f}s")

    # Save atomically
    tmp_n = neighbors_path + ".tmp.npy"
    tmp_d = distances_path + ".tmp.npy"
    np.save(tmp_n, all_neighbors)
    os.rename(tmp_n, neighbors_path)
    np.save(tmp_d, all_distances)
    os.rename(tmp_d, distances_path)

    # Record the input fingerprint with the final artifacts (review C11).
    if input_fp is not None:
        _write_knn_meta(tag, input_fp, config.knn_k_values())

    logger.info(f"    Saved: {neighbors_path}, {distances_path}")

    return all_distances, all_neighbors


def _search_knn_checkpointed(index, data, k, tag, is_gpu, input_fp):
    """Batch-resumable candidate search for the masked atom-token instrument."""
    n = len(data)
    npth = config.knn_neighbors_path_tag(tag, k)
    dpth = config.knn_distances_path_tag(tag, k)
    if os.path.exists(npth) and os.path.exists(dpth):
        config.check_input_fingerprint(_recorded_knn_fp(tag), input_fp,
                                       f"s04 final candidate kNN ({tag})", log=logger)
        return np.load(dpth, mmap_mode="r"), np.load(npth, mmap_mode="r")
    pn, pd = npth + ".partial.npy", dpth + ".partial.npy"
    progress = os.path.join(config.OUTPUT_DIR, f"knn_progress_k{k}_{tag}.json")
    expected = dict(input_fingerprint=input_fp, n=n, k=k, tag=tag)
    start = 0
    if os.path.exists(progress):
        with open(progress) as f:
            receipt = json.load(f)
        assert all(receipt.get(key) == value for key, value in expected.items())
        assert os.path.exists(pn) and os.path.exists(pd)
        start = int(receipt["next_row"])
        near = np.load(pn, mmap_mode="r+")
        dist = np.load(pd, mmap_mode="r+")
        assert near.shape == dist.shape == (n, k)
        logger.info(f"  [CHECKPOINT] candidate search resumes at {start:,}/{n:,}")
    else:
        near = np.lib.format.open_memmap(pn, mode="w+", dtype=np.int64, shape=(n, k))
        dist = np.lib.format.open_memmap(pd, mode="w+", dtype=np.float32, shape=(n, k))
    batch = 5000 if is_gpu else 50000
    t0 = time.time()
    for row in range(start, n, batch):
        end = min(row + batch, n)
        D, I = index.search(data[row:end].copy(), k)
        dist[row:end] = D
        near[row:end] = I
        if (row // batch) % 20 == 0 or end == n:
            near.flush(); dist.flush()
            tmp = progress + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(expected, next_row=end), f, indent=2)
            os.replace(tmp, progress)
            logger.info(f"    k={k} checkpointed candidate search: {end:,}/{n:,} "
                        f"({time.time()-t0:.0f}s this invocation)")
    near.flush(); dist.flush()
    os.replace(pn, npth); os.replace(pd, dpth)
    _write_knn_meta(tag, input_fp, [k])
    logger.info(f"  candidate search complete: {n:,} rows, k={k}")
    return dist, near


def _recall_diagnostics(data, tag):
    """Compare FAISS approximate neighbors against exact neighbors on a sample."""
    output_path = config.faiss_recall_path()
    if os.path.exists(output_path):
        logger.info(f"[CHECKPOINT] FAISS recall diagnostics already exist")
        return pd.read_csv(output_path)

    n_sample = min(config.FAISS_RECALL_SAMPLE_SIZE, data.shape[0])
    k_max = max(config.KNN_K_VALUES)
    d = data.shape[1]

    logger.info(f"FAISS recall diagnostics: {n_sample:,} samples, k_max={k_max}")
    rng = np.random.RandomState(config.RANDOM_STATE)
    sample_idx = rng.choice(data.shape[0], n_sample, replace=False)
    sample_data = data[sample_idx].copy()

    # Exact neighbors on sample
    logger.info("  Computing exact neighbors on sample...")
    exact_index = faiss.IndexFlatIP(d)
    exact_index.add(sample_data)
    _, exact_neighbors = exact_index.search(sample_data, k_max + 1)
    exact_neighbors = exact_neighbors[:, 1:]  # remove self
    del exact_index

    # Recall test: build an IVF on the sample and compare against exact (on the
    # sample). NOTE: this is a sample-on-sample proxy and does not measure the
    # production index's recall against full-scale data — treat as indicative.
    results = []
    logger.info("  Building FAISS IVF on sample for recall test...")
    quantizer = faiss.IndexFlatIP(d)
    nlist = min(256, n_sample // 40)
    ivf_index = faiss.IndexIVFFlat(quantizer, d, nlist,
                                    faiss.METRIC_INNER_PRODUCT)

    ngpus = 0 if _force_cpu() else faiss.get_num_gpus()
    if ngpus > 0:
        gpu_res = faiss.StandardGpuResources()
        gpu_ivf = faiss.index_cpu_to_gpu(gpu_res, 0, ivf_index)
        gpu_ivf.train(sample_data)
        ivf_index = faiss.index_gpu_to_cpu(gpu_ivf)
        del gpu_ivf, gpu_res
    else:
        ivf_index.train(sample_data)

    ivf_index.add(sample_data)
    ivf_index.nprobe = config.FAISS_NPROBE

    _, approx_neighbors = ivf_index.search(sample_data, k_max + 1)
    approx_neighbors = approx_neighbors[:, 1:]  # remove self
    del ivf_index

    for k in [10, 50, 100]:
        exact_k = exact_neighbors[:, :k]
        approx_k = approx_neighbors[:, :k]
        recalls = []
        for i in range(n_sample):
            ov = len(set(exact_k[i]) & set(approx_k[i]))
            recalls.append(ov / k)
        mean_recall = np.mean(recalls)
        results.append({
            'reduction': tag,
            'pca_dim': config.dim_from_tag(tag),
            'k': k,
            'nlist': nlist,
            'nprobe': config.FAISS_NPROBE,
            'mean_recall': mean_recall,
            'median_recall': np.median(recalls),
            'min_recall': np.min(recalls),
            'p10_recall': np.percentile(recalls, 10),
        })
        logger.info(f"    FAISS recall@{k}: mean={mean_recall:.4f}")

    del sample_data, exact_neighbors, approx_neighbors
    gc.collect()

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    logger.info(f"  Saved: {output_path}")
    return df


def _knn_sharded_gpu(mm, k_values, tag, max_shard_gb=None):
    """Full-data IVF kNN for tags whose GPU index exceeds VRAM (pca1024 29.5 GB,
    native1280 37 GB, native4096 118 GB). GPU IVFFlat stores vectors in **float32**,
    so a shard of m rows costs m*d*4 bytes; we size shards to `max_shard_gb`, build a
    GPU IVFFlat per shard, search ALL queries against each shard, and merge the global
    top-k (offsetting neighbor ids by shard start). Vectors are L2-normalized per chunk
    (cosine == inner product) so non-normalized PCA tags work too; native (already
    normed) is a harmless no-op. Base/queries are read from the memmap (fp16 native /
    fp32 pca) and cast to float32 per batch — never materialized whole."""
    # Fingerprint of s04's INPUT (the reduced/native mmap + its shape sidecar,
    # size/mtime_ns): merely reading the mmap changes neither, so a same-data
    # resume can never trip the check. Audit V2-07 / D16. Computed BEFORE the
    # entry guard so the final-exists skip is fingerprint-checked too (C11).
    input_fp = _knn_input_fp(tag)
    _check_final_knn_fp(tag, input_fp, k_values)

    # Entry guard (2026-06-07): the per-k final-write loop below already skips
    # existing artifacts, but without this check a relaunch re-pays the FULL
    # multi-hour sharded compute and then writes nothing (observed: vjepa2 chain
    # relaunch re-ran 2h of GPU kNN as a pure no-op).
    if all(os.path.exists(config.knn_neighbors_path_tag(tag, k)) and
           os.path.exists(config.knn_distances_path_tag(tag, k)) for k in k_values):
        logger.info(f"  [CHECKPOINT] sharded kNN: all k={sorted(k_values)} final "
                    f"artifacts exist -> skip")
        return
    n, d = mm.shape
    kmax = max(k_values)
    # Shard size and the index+scratch VRAM budget are sized for the 32 GB card by
    # default; a smaller device (e.g. a 24 GB 4090 running a second variant in
    # parallel) needs both lowered. Defaults reproduce the 32 GB behaviour exactly.
    if max_shard_gb is None:
        max_shard_gb = float(os.environ.get("S04_MAX_SHARD_GB", "16.0"))
    vram_budget_gb = float(os.environ.get("S04_VRAM_BUDGET_GB", "20.0"))
    rows_per_shard = max(1, int(max_shard_gb * 1e9 / (d * 4)))
    n_shards = (n + rows_per_shard - 1) // rows_per_shard
    logger.info(f"  SHARDED GPU kNN: {n:,}x{d}, kmax={kmax}, {n_shards} shards "
                f"of <= {rows_per_shard:,} rows (fp32 index <= {rows_per_shard*d*4/1e9:.0f} GB each)")
    # Per-shard checkpoint: each shard is a full ~40-min GPU pass over all 7.2M queries,
    # and a transient CUDA abort (e.g. host-thread starvation under heavy concurrent load)
    # kills the process uncatchably (SIGABRT). Persist the running top-k after every shard
    # so a re-run resumes from the next shard instead of redoing hours of work (native4096
    # = 8 shards). Checkpoint is keyed by tag+kmax+n_shards so a config change won't reuse it.
    ckpt_sim = os.path.join(config.OUTPUT_DIR, f"_sharded_ckpt_sim_{tag}.npy")
    ckpt_idx = os.path.join(config.OUTPUT_DIR, f"_sharded_ckpt_idx_{tag}.npy")
    ckpt_meta = os.path.join(config.OUTPUT_DIR, f"_sharded_ckpt_meta_{tag}.json")

    # Accumulator placement. best_sim + best_idx cover EVERY row (n*kmax*4 + n*kmax*8
    # = ~40 GB at n=16.6M, kmax=200; measured RSS 47.9 GB), so two variants cannot both
    # hold them in RAM on a 125 GB box — the aim_v2 run was OOM-killed doing exactly that
    # (2026-08-04), even with ManagedOOMPreference=avoid. S04_MMAP_ACCUM=1 backs them with
    # the checkpoint files instead: the pages become reclaimable page cache rather than
    # anonymous RSS, the access pattern is already sequential per query batch, and the
    # per-shard save collapses to a flush. Unset = the in-RAM arrays, byte-for-byte.
    use_mmap = os.environ.get("S04_MMAP_ACCUM", "").lower() in ("1", "true", "yes")

    def _fresh_accum():
        if not use_mmap:
            return (np.full((n, kmax), -np.inf, dtype=np.float32),
                    np.full((n, kmax), -1, dtype=np.int64))
        for p in (ckpt_sim, ckpt_idx):
            if os.path.exists(p):
                os.remove(p)
        a = np.lib.format.open_memmap(ckpt_sim, mode="w+", dtype=np.float32, shape=(n, kmax))
        b = np.lib.format.open_memmap(ckpt_idx, mode="w+", dtype=np.int64, shape=(n, kmax))
        for r0 in range(0, n, 1_000_000):   # chunked init: no 40 GB dirty-page spike
            r1 = min(r0 + 1_000_000, n)
            a[r0:r1] = -np.inf
            b[r0:r1] = -1
        a.flush(); b.flush()
        return a, b

    best_sim = best_idx = None
    start_shard = 0
    if os.path.exists(ckpt_meta) and os.path.exists(ckpt_sim) and os.path.exists(ckpt_idx):
        meta = None
        try:
            with open(ckpt_meta) as f:
                meta = json.load(f)
        except Exception as e:
            logger.warning(f"  [CHECKPOINT] failed to load ({e}) -> starting fresh")
        if meta is not None:
            if (meta.get("n_shards") == n_shards and meta.get("kmax") == kmax
                    and meta.get("n") == n and meta.get("d") == d):
                # Fingerprint guard on resume (V2-07): same n/d over CHANGED
                # data is exactly the corruption scenario — merging shards
                # computed on the old mmap with the new one. Legacy checkpoint
                # (no fingerprint recorded) warns; mismatch raises. This runs
                # OUTSIDE any try/except so the raise cannot be swallowed.
                config.check_input_fingerprint(
                    meta.get("input_fingerprint"), input_fp,
                    f"s04 sharded-kNN checkpoint ({os.path.basename(ckpt_meta)})",
                    log=logger,
                    rebuild_hint=f"_sharded_ckpt_*_{tag}.* in {config.OUTPUT_DIR}")
                try:
                    # mmap_mode=None reproduces the eager np.load exactly; 'r+' resumes
                    # in place (the checkpoint files ARE the accumulators, same .npy format).
                    mode = "r+" if use_mmap else None
                    sim_loaded = np.load(ckpt_sim, mmap_mode=mode)
                    idx_loaded = np.load(ckpt_idx, mmap_mode=mode)
                    next_shard = int(meta["next_shard"])
                    best_sim, best_idx = sim_loaded, idx_loaded
                    start_shard = next_shard
                    logger.info(f"  [CHECKPOINT] resuming sharded kNN from shard {start_shard+1}/{n_shards}"
                                f"{' (mmap-backed)' if use_mmap else ''}")
                except Exception as e:
                    logger.warning(f"  [CHECKPOINT] failed to load ({e}) -> starting fresh")
            else:
                logger.warning("  [CHECKPOINT] meta mismatch (config changed) -> ignoring stale checkpoint")

    if best_sim is None:
        best_sim, best_idx = _fresh_accum()
        if use_mmap:
            logger.info(f"  accumulators are mmap-backed ({ckpt_sim}, {ckpt_idx}) "
                        f"— ~{n*kmax*12/1e9:.0f} GB stays in page cache, not RSS")

    def _save_cols(path, arr, k):
        """Chunked column-slice write. np.save(arr[:, :k]) on a memmap materializes the
        whole (n,k) copy in RAM — the very spike this path exists to avoid."""
        tmp = path + ".tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=arr.dtype, shape=(n, k))
        for r0 in range(0, n, 1_000_000):
            r1 = min(r0 + 1_000_000, n)
            out[r0:r1] = arr[r0:r1, :k]
        out.flush(); del out
        os.rename(tmp, path)

    def _save_ckpt(next_shard):
        if use_mmap:
            best_sim.flush(); best_idx.flush()
        else:
            np.save(ckpt_sim + ".tmp.npy", best_sim); os.replace(ckpt_sim + ".tmp.npy", ckpt_sim)
            np.save(ckpt_idx + ".tmp.npy", best_idx); os.replace(ckpt_idx + ".tmp.npy", ckpt_idx)
        with open(ckpt_meta + ".tmp", "w") as f:
            json.dump({"next_shard": next_shard, "n_shards": n_shards,
                       "kmax": kmax, "n": n, "d": d,
                       "input_fingerprint": input_fp}, f)
        os.replace(ckpt_meta + ".tmp", ckpt_meta)
        logger.info(f"  [CHECKPOINT] saved after shard {next_shard}/{n_shards}")

    gpu_res = faiss.StandardGpuResources()
    gpu_res.setTempMemory(512 * 1024 * 1024)
    rng = np.random.RandomState(config.RANDOM_STATE)

    def _normed(a):
        # np.array(copy=True) guarantees a fresh, writable, C-contiguous float32 buffer.
        # (ascontiguousarray would alias an already-float32 contiguous memmap slice, which
        # is read-only -> the in-place `a /= nr` below would raise. fp16 native tags copied
        # implicitly via the dtype change, so this only bit the float32 pca path.)
        a = np.array(a, dtype=np.float32, order='C', copy=True)
        nr = np.linalg.norm(a, axis=1, keepdims=True)
        np.maximum(nr, 1e-12, out=nr)
        a /= nr
        return a

    for s in range(start_shard, n_shards):
        s0, s1 = s * rows_per_shard, min((s + 1) * rows_per_shard, n)
        m = s1 - s0
        logger.info(f"  [shard {s+1}/{n_shards}] base rows {s0:,}..{s1:,} ({m:,})")
        shard = _normed(mm[s0:s1])
        nlist = min(config.FAISS_NLIST, max(1, m // 39))
        cpu_idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist,
                                     faiss.METRIC_INNER_PRODUCT)
        idx = faiss.index_cpu_to_gpu(gpu_res, 0, cpu_idx)
        idx.train(shard[rng.choice(m, min(m, nlist * 256), replace=False)])
        for a in range(0, m, 500_000):
            idx.add(shard[a:min(a + 500_000, m)])
        idx.nprobe = config.FAISS_NPROBE
        del shard; gc.collect()
        # GPU IVFFlat search allocates a scratch buffer of ~qb * nprobe * d * 4 bytes (it holds
        # nprobe lists' worth of d-dim vectors per query); this is NOT bounded by setTempMemory.
        # The dominant term scales with d, so a fixed qb is wrong: at qb=8k it is ~4 GB for
        # pca1024 (d=1024, OK) but ~16 GB for native4096 (d=4096) which, on top of the ~16 GB
        # resident shard index, overflows the 32 GB card. Size qb so index + scratch fit with
        # headroom: scratch budget = (24 GB usable - resident index) -> total <= 24 GB.
        # Budget 20 GB for index+scratch (not 32): faiss adds its own working/pool overhead, so
        # a "24 GB" model actually resided ~30.7 GB on native4096 — too close to the 32 GB ceiling.
        index_gb = m * d * 4 / 1e9
        scratch_budget = max(1.0e9, (vram_budget_gb - index_gb) * 1e9)
        qb = int(scratch_budget / (config.FAISS_NPROBE * d * 4))
        qb = max(1_000, min(8_000, qb))
        logger.info(f"    search qb={qb:,} (scratch ~{qb*config.FAISS_NPROBE*d*4/1e9:.1f} GB "
                    f"+ index ~{index_gb:.0f} GB, budget {vram_budget_gb:.0f} GB)")
        for q0 in range(0, n, qb):
            q1 = min(q0 + qb, n)
            D, I = idx.search(_normed(mm[q0:q1]), kmax)
            I = I.astype(np.int64) + s0
            msim = np.concatenate([best_sim[q0:q1], D], axis=1)
            midx = np.concatenate([best_idx[q0:q1], I], axis=1)
            top = np.argpartition(-msim, kmax - 1, axis=1)[:, :kmax]
            rows = np.arange(q1 - q0)[:, None]
            sel = msim[rows, top]
            order = np.argsort(-sel, axis=1)
            best_sim[q0:q1] = sel[rows, order]
            best_idx[q0:q1] = midx[rows, top][rows, order]
            del D, I, msim, midx
            if (q0 // qb) % 20 == 0:
                logger.info(f"    shard {s+1}: merged queries {q1:,}/{n:,}")
        del idx; gc.collect()
        _save_ckpt(s + 1)
    for k in k_values:
        npath = config.knn_neighbors_path_tag(tag, k)
        dpath = config.knn_distances_path_tag(tag, k)
        if os.path.exists(npath) and os.path.exists(dpath):
            continue
        if use_mmap:
            _save_cols(npath, best_idx, k)
            _save_cols(dpath, best_sim, k)
        else:
            np.save(npath + ".tmp.npy", best_idx[:, :k]); os.rename(npath + ".tmp.npy", npath)
            np.save(dpath + ".tmp.npy", best_sim[:, :k]); os.rename(dpath + ".tmp.npy", dpath)
        logger.info(f"  saved sharded kNN k={k}: {npath}")
    # Record the input fingerprint alongside the final artifacts (review C11)
    # BEFORE dropping the checkpoint scratch (its meta was the only carrier).
    _write_knn_meta(tag, input_fp, k_values)
    # All shards merged and final kNN written -> drop the checkpoint scratch. Release the
    # mmap handles first: the files ARE the accumulators on that path.
    del best_sim, best_idx
    gc.collect()
    for p in (ckpt_sim, ckpt_idx, ckpt_meta):
        if os.path.exists(p):
            os.remove(p)


def run():
    logger.info("=" * 60)
    logger.info("STEP 4: FAISS kNN Search")
    logger.info("=" * 60)

    t0 = time.time()

    tag = config.active_reduction_tag()
    logger.info(f"Using reduction: {tag}")

    # Load reduced embeddings (tag-aware: pca/umap/pacmap=float32, native=float16)
    red_mmap = config.load_reduced(tag, mode='r')
    logger.info(f"Loaded reduced embeddings: {red_mmap.shape}")

    # GPU IVFFlat stores vectors in float32 regardless of the fp16 cloner option, so the
    # resident index costs n_rows*n_dim*4 bytes. ANY tag whose float32 index won't safely
    # fit the 32 GB card (pca1024 ~29.5 GB, native1280 ~37 GB, native4096 ~118 GB) is
    # routed to the sharded GPU kNN; smaller tags (<= pca512 ~15 GB) use the fast
    # single-index path below. (The old gate only matched native* and sized by fp16 d*2,
    # so pca1024 fell through to the single-index path and OOM'd.)
    n_rows, n_dim = red_mmap.shape
    fp32_index_gb = n_rows * n_dim * 4 / 1e9
    if fp32_index_gb > 24.0:
        logger.info(f"  {tag}: fp32 GPU index ~{fp32_index_gb:.0f} GB exceeds safe VRAM "
                    f"-> SHARDED GPU kNN (full-data, IVF per shard)")
        _knn_sharded_gpu(red_mmap, config.knn_k_values(), tag)
        logger.info(f"\nFAISS kNN (sharded) step complete in {(time.time()-t0)/60:.1f} min")
        return

    # Input fingerprint for the single-index path's final artifacts (review
    # C11): checked on every final-exists skip, recorded next to the .npy set.
    input_fp = _knn_input_fp(tag)

    # We need contiguous float32 data for FAISS
    logger.info("Loading reduced data into contiguous array...")
    data = np.array(red_mmap, dtype=np.float32)
    logger.info(f"  Data shape: {data.shape}, size: {data.nbytes / 1e9:.1f} GB")

    # L2-normalize the PCA embeddings for inner product = cosine similarity
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    data = data / norms
    del norms

    # Build index
    index, gpu_res, is_gpu = _build_index(data, tag)

    # Search for each k (reference-only mode restricts to the reference k)
    for k in config.knn_k_values():
        logger.info(f"\n--- kNN k={k} ---")
        _search_knn(index, data, k, tag, is_gpu=is_gpu, input_fp=input_fp)

    del index, gpu_res
    gc.collect()

    if config.VARIANT == "vitl_maskaware_regionmean_v2":
        logger.info("Candidate-only neighbor search complete; exact atom-token rerank follows.")
        return

    # Recall diagnostics
    logger.info("\n--- FAISS Recall Diagnostics ---")
    _recall_diagnostics(data, tag)

    del data
    gc.collect()

    elapsed = time.time() - t0
    logger.info(f"\nFAISS kNN step complete in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    run()

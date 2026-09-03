"""
Step 05: Graph Construction
==============================
Constructs undirected kNN graphs (symmetric union, mutual intersection, and
their SNN-Jaccard reweightings) from the s04 FAISS neighbor arrays. Stored as
scipy sparse CSR matrices.

STREAMING SYMMETRIZATION (2026-07-16, WSF_READINESS B4): the legacy path built
a directed CSR and computed ``directed.maximum(directed.T)``, holding directed
+ transpose + result co-resident (plus silent int32->int64 index-upcast
temporaries inside scipy) — at v2 scale (13.8M rows x k=200 ~ 2.76B directed /
~4.5B stored undirected edges) that peaks past the 125 GB box. The build now
streams straight from the (memmapped) kNN arrays, never materializing a
directed matrix or its transpose:

  1. forward + reverse degree counting (chunked numpy; reverse via bincount),
  2. ONE over-allocated slot region per row (forward ++ reverse edges),
  3. numpy forward fill + serial-numba reverse scatter fill,
  4. parallel per-row sort + dedup (union: max weight; intersection: mean
     weight, kept only when both directions exist),
  5. serial in-place compaction, then an IN-PLACE realloc shrink of the slot
     buffers to the surviving nnz (returning a [:nnz] view would pin the full
     over-allocation through the SNN kernels / CSR / save),
  6. final CSR (int64 index arrays whenever the slot count exceeds int32, so
     scipy never upcast-copies billions of indices at construction).

V2-SCALE PEAK (2026-07-17, corpus growth 13.8M -> ~17M): at N~16.97M x k=200
the slot count is ~6.8B, so the int64 slot indices alone are ~54 GB. The
mutual_snn_jaccard double build (union neighborhood sets + mutual mask
co-resident for the masked kernel) peaked at ~119-123 GB pre-fix — over the
125 GB box once OS + concurrent jobs are counted. Fixed by (a) the in-place
nnz shrink above and (b) building the union NEIGHBORHOOD structure of
mutual_snn_jaccard with int32 indices (`int32_indices=True`): it is mask-only,
never a scipy CSR, and column ids < N always fit int32. Post-fix worst-case
step peak is the symmetric/mutual build at ~83 GB (N=17M) / ~68 GB (N=13.8M).

Parity with the legacy scipy construction is validated by ``--selftest`` on
synthetic kNN arrays (all four graph types, self-hits + invalid -1 padding).
Two documented deltas vs legacy, both vacuous on real s04 output: duplicate
neighbor ids within one kNN row dedup to max weight (legacy scipy binops
summed them; FAISS never emits duplicates), and edges whose similarity is <= 0
are kept in the SNN adjacency (legacy's ``> 0`` mask dropped them; top-k
cosine neighbors never have sim <= 0).

CHECKPOINT SAFETY (B3): each saved graph gets a ``.inputs.json`` sidecar with
the stat fingerprint of the s04 kNN arrays; on resume an existing graph is
verified via config.check_input_fingerprint (legacy graphs without a sidecar
warn-and-proceed; a mismatch RAISES — the M-ladder swaps embeddings at the
same N and same filenames, so no shape check would catch it).

Outputs:
  - graph_{type}_k{k}_{tag}.npz (+ .inputs.json fingerprint sidecar)
  - graph_stats.csv
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import gc
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s05_graph")


import numba

# Rows per streaming chunk when reading the (memmapped) kNN arrays. 250k rows x
# k=200 x int64 ~ 400 MB per chunk copy — bounded regardless of N.
CHUNK_ROWS = 250_000


@numba.njit(parallel=True, fastmath=True)
def _numba_snn_jaccard_direct(indptr, indices, out_data):
    n = len(indptr) - 1
    for u in numba.prange(n):
        start_u = indptr[u]
        end_u = indptr[u+1]
        deg_u = end_u - start_u
        if deg_u == 0:
            continue

        for e in range(start_u, end_u):
            v = indices[e]

            start_v = indptr[v]
            end_v = indptr[v+1]
            deg_v = end_v - start_v

            # Two-pointer intersection of sorted lists N(u) and N(v)
            intersect = 0
            p_u = start_u
            p_v = start_v

            while p_u < end_u and p_v < end_v:
                val_u = indices[p_u]
                val_v = indices[p_v]
                if val_u == val_v:
                    intersect += 1
                    p_u += 1
                    p_v += 1
                elif val_u < val_v:
                    p_u += 1
                else:
                    p_v += 1

            union = deg_u + deg_v - intersect
            if union > 0:
                out_data[e] = intersect / union
            else:
                out_data[e] = 0.0

@numba.njit(parallel=True, fastmath=True)
def _numba_snn_jaccard_masked(A_indptr, A_indices, mask_indptr, mask_indices, out_data):
    n = len(mask_indptr) - 1
    for u in numba.prange(n):
        start_u_A = A_indptr[u]
        end_u_A = A_indptr[u+1]
        deg_u_A = end_u_A - start_u_A

        start_u_mask = mask_indptr[u]
        end_u_mask = mask_indptr[u+1]

        for e in range(start_u_mask, end_u_mask):
            v = mask_indices[e]

            start_v_A = A_indptr[v]
            end_v_A = A_indptr[v+1]
            deg_v_A = end_v_A - start_v_A

            # Two-pointer intersection of sorted lists N(u) and N(v)
            intersect = 0
            p_u = start_u_A
            p_v = start_v_A

            while p_u < end_u_A and p_v < end_v_A:
                val_u = A_indices[p_u]
                val_v = A_indices[p_v]
                if val_u == val_v:
                    intersect += 1
                    p_u += 1
                    p_v += 1
                elif val_u < val_v:
                    p_u += 1
                else:
                    p_v += 1

            union = deg_u_A + deg_v_A - intersect
            if union > 0:
                out_data[e] = intersect / union
            else:
                out_data[e] = 0.0

def _snn_jaccard_edgewise(A, n, edge_mask=None):
    """Compute SNN-Jaccard weights on the edges of `edge_mask` (defaults to A)
    using an ultra-fast parallel Numba routine. (Retained for the --selftest
    legacy reference; production graph types call the kernels directly on the
    streamed structures.)
    """
    A = A.tocsr()
    # The Numba two-pointer intersection REQUIRES per-row column indices to be
    # ascending. scipy's binary ops usually return canonical (sorted) form, but
    # that is not guaranteed across versions/paths — an unsorted row would make
    # the intersection silently undercount and corrupt every Jaccard weight with
    # no error. sort_indices() is cheap and makes the contract explicit.
    A.sort_indices()
    if edge_mask is None:
        logger.info("    Computing SNN-Jaccard in parallel via Numba...")
        out_data = np.zeros_like(A.indices, dtype=np.float32)
        t_start = time.time()
        _numba_snn_jaccard_direct(A.indptr, A.indices, out_data)
        logger.info(f"    Completed SNN-Jaccard in {time.time() - t_start:.2f}s")
        return sparse.csr_matrix((out_data, A.indices, A.indptr), shape=(n, n))
    else:
        logger.info("    Computing SNN-Jaccard (Masked) in parallel via Numba...")
        edge_mask_csr = edge_mask.tocsr()
        edge_mask_csr.sort_indices()
        out_data = np.zeros_like(edge_mask_csr.indices, dtype=np.float32)
        t_start = time.time()
        _numba_snn_jaccard_masked(A.indptr, A.indices, edge_mask_csr.indptr, edge_mask_csr.indices, out_data)
        logger.info(f"    Completed Masked SNN-Jaccard in {time.time() - t_start:.2f}s")
        return sparse.csr_matrix((out_data, edge_mask_csr.indices, edge_mask_csr.indptr), shape=(n, n))


# ---------------------------------------------------------------------------
# Streaming undirected-structure builder (B4)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _numba_reverse_fill(neigh, dist, row0, cursor, indices, data, need_w):
    """Scatter the reverse edges of one kNN chunk: for every valid forward edge
    (i -> j) append (j, col=i, weight=w_ij) at cursor[j]. SERIAL by design —
    parallelizing races on cursor[j]; this pass is memory-bandwidth bound."""
    m, kk = neigh.shape
    for r in range(m):
        i = row0 + r
        for c in range(kk):
            j = neigh[r, c]
            if j < 0 or j == i:
                continue
            p = cursor[j]
            indices[p] = i
            if need_w:
                data[p] = dist[r, c]
            cursor[j] = p + 1


@numba.njit(parallel=True, cache=True)
def _numba_sort_dedup(slot_indptr, indices, data, new_counts, union_mode, need_w):
    """Per row: sort the (forward ++ reverse) slot region by column and dedup.
    union_mode=True  -> keep every distinct column, weight = max over duplicates
                        (an edge present in both directions appears twice).
    union_mode=False -> INTERSECTION: keep only columns appearing >= 2 times
                        (mutual edges), weight = mean over duplicates.
    Writes the surviving entries to the FRONT of each row's region and the
    per-row survivor count into new_counts."""
    n = new_counts.shape[0]
    for i in numba.prange(n):
        a = slot_indptr[i]
        b = slot_indptr[i + 1]
        m = b - a
        if m <= 0:
            new_counts[i] = 0
            continue
        seg = indices[a:b].copy()
        # data must be read from a COPY as well: the compacted write position
        # (a+w) can overtake un-consumed source positions (a+order[t2]) —
        # in-place reads would consume already-overwritten weights.
        if need_w:
            wseg = data[a:b].copy()
        else:
            wseg = data[:1]  # dummy, never read
        order = np.argsort(seg)
        w = 0
        t = 0
        while t < m:
            col = seg[order[t]]
            acc = 0.0
            if need_w:
                acc = float(wseg[order[t]])
            cnt = 1
            t2 = t + 1
            while t2 < m and seg[order[t2]] == col:
                if need_w:
                    v = float(wseg[order[t2]])
                    if union_mode:
                        if v > acc:
                            acc = v
                    else:
                        acc += v
                cnt += 1
                t2 += 1
            if union_mode or cnt >= 2:
                indices[a + w] = col
                if need_w:
                    if union_mode:
                        data[a + w] = acc
                    else:
                        data[a + w] = acc / cnt
                w += 1
            t = t2
        new_counts[i] = w


@numba.njit(cache=True)
def _numba_compact(slot_indptr, new_counts, indices, data, need_w):
    """Left-compact the per-row survivor prefixes into a contiguous CSR layout.
    SERIAL (in-place move-left is only safe processed in row order)."""
    n = new_counts.shape[0]
    w = np.int64(0)
    for i in range(n):
        a = slot_indptr[i]
        c = new_counts[i]
        if w != a:
            for t in range(c):
                indices[w + t] = indices[a + t]
                if need_w:
                    data[w + t] = data[a + t]
        w += c
    return w


def _build_undirected_structure(neighbors, distances, n, k, mode,
                                need_weights, chunk_rows=CHUNK_ROWS,
                                int32_indices=False):
    """Streamed union/intersection of the directed kNN with its transpose.

    mode='union'        -> edge iff i->j OR j->i, weight = max(w_ij, w_ji)
    mode='intersection' -> edge iff i->j AND j->i, weight = avg(w_ij, w_ji)

    Never materializes a directed CSR or its transpose. Returns
    (indptr int64, indices, data-or-None); indices are int64 whenever the
    over-allocated slot count exceeds int32 (avoids scipy's silent upcast-copy
    of billion-entry index arrays at csr_matrix construction).

    int32_indices=True is for MASK-ONLY structures (never handed to scipy):
    the indices only need to hold column ids < n, halving the dominant
    allocation (v2 scale: ~54 GB -> ~27 GB for the mutual_snn_jaccard
    neighborhood sets). Do NOT use it for a structure that becomes the final
    CSR — its int64 indptr would force a scipy upcast-copy of the indices.
    """
    assert mode in ("union", "intersection")
    t0 = time.time()

    # --- pass 1: forward + reverse degrees (chunked) ---
    fwd = np.zeros(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = np.array(neighbors[start:end], dtype=np.int64, copy=True)
        row_ids = np.arange(start, end, dtype=np.int64)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        fwd[start:end] = keep.sum(axis=1, dtype=np.int64)
        kept = neigh[keep]
        if kept.size:
            rev += np.bincount(kept, minlength=n)
        del neigh, keep, kept
    total_slots = int((fwd + rev).sum())
    slot_indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(fwd + rev, out=slot_indptr[1:])
    if int32_indices and n <= np.iinfo(np.int32).max:
        # mask-only structure: column ids < n fit int32 regardless of nnz
        idx_dtype = np.int32
    else:
        idx_dtype = np.int64 if total_slots > np.iinfo(np.int32).max else np.int32
    logger.info(f"    streaming {mode}: {total_slots:,} slots "
                f"(indices dtype {np.dtype(idx_dtype).name}, "
                f"degrees pass {time.time()-t0:.0f}s)")

    indices = np.empty(total_slots, dtype=idx_dtype)
    data = (np.empty(total_slots, dtype=np.float32) if need_weights
            else np.empty(1, dtype=np.float32))  # dummy keeps numba typing stable

    # --- pass 2a: forward fill (vectorized numpy) ---
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = np.array(neighbors[start:end], dtype=np.int64, copy=True)
        row_ids = np.arange(start, end, dtype=np.int64)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        counts = keep.sum(axis=1, dtype=np.int64)
        total = int(counts.sum())
        if total == 0:
            continue
        base = slot_indptr[start:end]
        cum = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=cum[1:])
        pos = np.repeat(base, counts) + (np.arange(total, dtype=np.int64)
                                         - np.repeat(cum[:-1], counts))
        indices[pos] = neigh[keep]
        if need_weights:
            dist = np.array(distances[start:end], dtype=np.float32, copy=True)
            data[pos] = dist[keep]
            del dist
        del neigh, keep, pos

    # --- pass 2b: reverse fill (serial numba scatter) ---
    cursor = (slot_indptr[:-1] + fwd).copy()
    dummy = np.zeros((1, 1), dtype=np.float32)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = np.array(neighbors[start:end], dtype=np.int64, copy=True)
        if need_weights:
            dist = np.array(distances[start:end], dtype=np.float32, copy=True)
        else:
            dist = dummy
        _numba_reverse_fill(neigh, dist, start, cursor, indices, data,
                            need_weights)
        del neigh
    if not np.array_equal(cursor, slot_indptr[1:]):
        raise RuntimeError("s05 streaming build: reverse-fill cursor mismatch "
                           "(internal invariant violated — refusing to emit a "
                           "corrupt graph)")
    del cursor, fwd, rev
    gc.collect()

    # --- pass 3: per-row sort + dedup (parallel) ---
    new_counts = np.empty(n, dtype=np.int64)
    _numba_sort_dedup(slot_indptr, indices, data, new_counts,
                      mode == "union", need_weights)

    # --- pass 4: in-place compaction ---
    nnz = int(_numba_compact(slot_indptr, new_counts, indices, data,
                             need_weights))
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(new_counts, out=indptr[1:])
    if int(indptr[-1]) != nnz:
        raise RuntimeError("s05 streaming build: compaction count mismatch")
    del slot_indptr, new_counts
    # IN-PLACE realloc shrink of the over-allocated slot buffers to nnz
    # (glibc mremap: no old+new co-residency). A `[:nnz]` view would keep the
    # FULL slot allocation (v2: ~54 GB) alive through the downstream SNN
    # kernels / CSR construction / save. refcheck=False is safe here: both
    # arrays are locally owned with no exported views at this point.
    indices.resize(nnz, refcheck=False)
    if need_weights:
        data.resize(nnz, refcheck=False)
    logger.info(f"    streaming {mode}: {nnz:,} undirected-stored edges "
                f"({time.time()-t0:.0f}s total)")
    return indptr, indices, (data if need_weights else None)


def _construct_graph(neighbors, distances, n, k, graph_type):
    """Build one undirected graph CSR via the streaming builder (no directed
    matrix, no transpose, no scipy binop temporaries)."""
    if graph_type == "symmetric":
        # Keep edge if i->j OR j->i, weight = max(w_ij, w_ji)
        indptr, idx, dat = _build_undirected_structure(
            neighbors, distances, n, k, mode="union", need_weights=True)
        graph = sparse.csr_matrix((dat, idx, indptr), shape=(n, n), copy=False)
    elif graph_type == "mutual":
        # Keep edge only if i->j AND j->i, weight = avg(w_ij, w_ji)
        indptr, idx, dat = _build_undirected_structure(
            neighbors, distances, n, k, mode="intersection", need_weights=True)
        graph = sparse.csr_matrix((dat, idx, indptr), shape=(n, n), copy=False)
    elif graph_type == "snn_jaccard":
        # Jaccard over the symmetric-union neighborhood sets; weights of the
        # union are irrelevant (structure only), so never allocated.
        indptr, idx, _ = _build_undirected_structure(
            neighbors, distances, n, k, mode="union", need_weights=False)
        out_data = np.zeros(idx.shape[0], dtype=np.float32)
        t1 = time.time()
        logger.info("    Computing SNN-Jaccard in parallel via Numba...")
        _numba_snn_jaccard_direct(indptr, idx, out_data)
        logger.info(f"    Completed SNN-Jaccard in {time.time()-t1:.2f}s")
        graph = sparse.csr_matrix((out_data, idx, indptr), shape=(n, n),
                                  copy=False)
    elif graph_type == "mutual_snn_jaccard":
        # SNN Jaccard scored only on the mutual edges, with neighborhood sets
        # taken from the full symmetric union (same semantics as legacy).
        # The union structure is MASK-ONLY (never a scipy CSR) -> int32
        # indices; combined with the builder's in-place nnz shrink this keeps
        # the a+m co-resident double build under ~85 GB at N~17M x k=200
        # (was ~119-123 GB with two full int64 slot buffers pinned).
        a_indptr, a_idx, _ = _build_undirected_structure(
            neighbors, distances, n, k, mode="union", need_weights=False,
            int32_indices=True)
        m_indptr, m_idx, _ = _build_undirected_structure(
            neighbors, distances, n, k, mode="intersection", need_weights=False)
        out_data = np.zeros(m_idx.shape[0], dtype=np.float32)
        t1 = time.time()
        logger.info("    Computing SNN-Jaccard (Masked) in parallel via Numba...")
        _numba_snn_jaccard_masked(a_indptr, a_idx, m_indptr, m_idx, out_data)
        logger.info(f"    Completed Masked SNN-Jaccard in {time.time()-t1:.2f}s")
        del a_indptr, a_idx
        gc.collect()
        graph = sparse.csr_matrix((out_data, m_idx, m_indptr), shape=(n, n),
                                  copy=False)
    else:
        raise ValueError(f"unknown graph_type {graph_type!r}")

    # Self-loops are excluded by construction. Drop explicit zeros (zero-weight
    # Jaccard edges) below the scipy memory-spike threshold — parity with the
    # legacy small-graph cleanup; large graphs keep them (documented, as before).
    if graph.nnz < 500_000_000:
        graph.eliminate_zeros()
    else:
        logger.info("    Skipping eliminate_zeros to prevent SciPy memory "
                    "spikes on large graph.")
    return graph


# ---------------------------------------------------------------------------
# Legacy construction (SELFTEST REFERENCE ONLY — holds directed + transpose
# co-resident; never call at production scale)
# ---------------------------------------------------------------------------
def _build_directed_csr(neighbors, distances, n, k, chunk_rows=100_000):
    """Directed kNN CSR (legacy helper, kept for the --selftest reference)."""
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = neighbors[start:end]
        row_ids = np.arange(start, end, dtype=neigh.dtype)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        indptr[start + 1:end + 1] = keep.sum(axis=1, dtype=np.int64)

    np.cumsum(indptr, out=indptr)
    nnz = int(indptr[-1])

    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float32)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = neighbors[start:end]
        dist = distances[start:end]
        row_ids = np.arange(start, end, dtype=neigh.dtype)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        out_start = int(indptr[start])
        out_end = int(indptr[end])
        indices[out_start:out_end] = neigh[keep].astype(np.int32, copy=False)
        data[out_start:out_end] = dist[keep].astype(np.float32, copy=False)

    directed = sparse.csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
    directed.sort_indices()
    return directed


def _legacy_construct_graph(neighbors, distances, n, k, graph_type):
    """The pre-2026-07-16 scipy construction, verbatim semantics — used only as
    the --selftest ground truth for the streaming builder."""
    directed = _build_directed_csr(neighbors, distances, n, k)
    if graph_type == "symmetric":
        graph = directed.maximum(directed.T)
    elif graph_type == "mutual":
        mask_ij = (directed > 0).astype(np.float32)
        mask_ji = (directed.T > 0).astype(np.float32)
        mutual_mask = mask_ij.multiply(mask_ji)
        graph = (directed + directed.T).multiply(mutual_mask) * 0.5
    elif graph_type == "snn_jaccard":
        A = (directed.maximum(directed.T) > 0).astype(np.int32).tocsr()
        graph = _snn_jaccard_edgewise(A, n)
    elif graph_type == "mutual_snn_jaccard":
        mask_ij = (directed > 0)
        mutual_mask = mask_ij.multiply(directed.T > 0).astype(np.int32).tocsr()
        A = (directed.maximum(directed.T) > 0).astype(np.int32).tocsr()
        graph = _snn_jaccard_edgewise(A, n, edge_mask=mutual_mask)
    else:
        raise ValueError(graph_type)
    graph = graph.tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph


def _csr_equal(a, b, tol=1e-6):
    a = a.tocsr(); b = b.tocsr()
    a.sort_indices(); b.sort_indices()
    return (a.shape == b.shape
            and np.array_equal(np.asarray(a.indptr, dtype=np.int64),
                               np.asarray(b.indptr, dtype=np.int64))
            and np.array_equal(np.asarray(a.indices, dtype=np.int64),
                               np.asarray(b.indices, dtype=np.int64))
            and np.allclose(np.asarray(a.data, dtype=np.float64),
                            np.asarray(b.data, dtype=np.float64), atol=tol))


def selftest():
    """Validate the streaming builder against the legacy scipy construction on
    synthetic kNN arrays (all four graph types; self-hits at col 0 and -1
    padding included, like real FAISS output). Raises SystemExit on mismatch."""
    logger.info("s05 --selftest: streaming builder vs legacy scipy construction")
    rng = np.random.RandomState(0)
    failures = 0
    for (n, k) in [(400, 8), (223, 5)]:
        neighbors = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            neighbors[i] = rng.choice(n, size=k, replace=False)
        # weights strictly > 0: legacy `> 0` masks drop sim<=0 edges (a
        # documented, vacuous-on-real-data delta — see module docstring)
        distances = rng.uniform(0.05, 1.0, size=(n, k)).astype(np.float32)
        # FAISS-like self hits at col 0 for ~half the rows + -1 padding tails
        self_rows = rng.rand(n) < 0.5
        neighbors[self_rows, 0] = np.flatnonzero(self_rows)
        inv_rows = rng.choice(n, n // 7, replace=False)
        neighbors[inv_rows, k - 1] = -1
        for gt in config.GRAPH_TYPES:
            new = _construct_graph(neighbors, distances, n, k, gt)
            ref = _legacy_construct_graph(neighbors, distances, n, k, gt)
            ok = _csr_equal(new, ref)
            logger.info(f"  n={n} k={k} {gt}: {'OK' if ok else 'MISMATCH'} "
                        f"(nnz new={new.nnz:,} ref={ref.nnz:,})")
            if not ok:
                failures += 1
    # Mixed-dtype masked-kernel parity: at production scale the union
    # neighborhood structure is int32 (mask-only) while the mutual mask is a
    # CSR-bound int64 structure — small selftest inputs stay int32 end-to-end,
    # so exercise the (int32 A_indices, int64 mask_indices) specialization
    # explicitly against the all-int32 output.
    n, k = 400, 8
    neighbors = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        neighbors[i] = rng.choice(n, size=k, replace=False)
    distances = rng.uniform(0.05, 1.0, size=(n, k)).astype(np.float32)
    a_indptr, a_idx, _ = _build_undirected_structure(
        neighbors, distances, n, k, mode="union", need_weights=False,
        int32_indices=True)
    m_indptr, m_idx, _ = _build_undirected_structure(
        neighbors, distances, n, k, mode="intersection", need_weights=False)
    if a_idx.dtype != np.int32:
        raise SystemExit("s05 selftest FAILED: int32_indices=True did not "
                         f"yield int32 indices (got {a_idx.dtype})")
    out_32 = np.zeros(m_idx.shape[0], dtype=np.float32)
    _numba_snn_jaccard_masked(a_indptr, a_idx, m_indptr, m_idx, out_32)
    out_64 = np.zeros(m_idx.shape[0], dtype=np.float32)
    _numba_snn_jaccard_masked(a_indptr, a_idx, m_indptr,
                              m_idx.astype(np.int64), out_64)
    if not np.array_equal(out_32, out_64):
        failures += 1
        logger.info("  mixed-dtype masked kernel: MISMATCH")
    else:
        logger.info("  mixed-dtype masked kernel (int32 union / int64 mask): OK")
    if failures:
        raise SystemExit(f"s05 selftest FAILED: {failures} graph-type mismatch(es)")
    logger.info("s05 selftest PASSED: all graph types match the legacy construction")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def _stats_row_exists(graph_type, k, tag):
    """True iff graph_stats.csv already carries the row for this config (so a
    checkpointed graph need not be re-loaded just to recompute stats)."""
    p = config.graph_stats_path()
    if not os.path.exists(p):
        return False
    try:
        df = pd.read_csv(p)
    except Exception:
        return False
    if 'reduction' not in df.columns:
        if 'pca_dim' in df.columns:
            df['reduction'] = 'pca' + df['pca_dim'].astype(int).astype(str)
        else:
            return False
    m = ((df['graph_type'].astype(str) == str(graph_type))
         & (df['k'].astype(int) == int(k))
         & (df['reduction'].astype(str) == str(tag)))
    return bool(m.any())


def _compute_graph_stats(graphs, k, tag, append=True):
    """Compute and save graph statistics."""
    output_path = config.graph_stats_path()

    records = []
    for graph_type, graph in graphs.items():
        n = graph.shape[0]

        # Degree distribution (symmetric -> degree = row count of nonzeros)
        # Using np.diff(graph.indptr) is highly optimized and uses almost zero RAM
        degrees = np.diff(graph.indptr)

        # Connected components — skipped above 500M stored edges to prevent
        # memory OOM crashes. NOTE (v2 scale): at N2~13.8M this threshold is
        # crossed by EVERY graph type at k>=50 (mutual included), so v2
        # graph_stats rows carry -1 here by design; connectivity of the
        # reference graph is characterized downstream (s07i H0 / GPU-MST
        # component counts), not here.
        if graph.nnz < 500_000_000:
            logger.info(f"    Computing connected components for {graph_type}...")
            n_components, component_labels = sparse.csgraph.connected_components(
                graph, directed=False
            )
            component_sizes = np.bincount(component_labels)
            giant_component_size = component_sizes.max()
            giant_component_pct = giant_component_size / n * 100
        else:
            logger.info(f"    Skipping connected components analysis for {graph_type} to prevent memory OOM crash.")
            n_components = -1
            giant_component_size = -1
            giant_component_pct = -1.0

        isolated = (degrees == 0).sum()

        # Edge weight quantiles
        edge_weights = graph.data
        if len(edge_weights) > 0:
            # For extremely large graphs, estimate percentiles on a sample.
            # WITH-replacement randint indexing: choice(replace=False) on a
            # billion-entry array materializes a full permutation (~16 GB +
            # minutes); replacement is statistically irrelevant for percentile
            # estimation at 1M draws.
            if len(edge_weights) > 10_000_000:
                rng = np.random.default_rng(config.RANDOM_STATE)
                sample_idx = rng.integers(0, len(edge_weights), size=1_000_000)
                w_quantiles = np.percentile(edge_weights[sample_idx],
                                            [10, 25, 50, 75, 90])
            else:
                w_quantiles = np.percentile(edge_weights, [10, 25, 50, 75, 90])
        else:
            w_quantiles = [0] * 5

        record = {
            'graph_type': graph_type,
            'k': k,
            'reduction': tag,
            'pca_dim': config.dim_from_tag(tag),
            'n_nodes': n,
            'n_edges': graph.nnz // 2,  # undirected
            'avg_degree': degrees.mean(),
            'median_degree': np.median(degrees),
            'min_degree': degrees.min(),
            'max_degree': degrees.max(),
            'p10_degree': np.percentile(degrees, 10),
            'p25_degree': np.percentile(degrees, 25),
            'p75_degree': np.percentile(degrees, 75),
            'p90_degree': np.percentile(degrees, 90),
            'n_connected_components': n_components,
            'giant_component_pct': giant_component_pct,
            'giant_component_size': int(giant_component_size),
            'n_isolated_nodes': int(isolated),
            'edge_weight_p10': w_quantiles[0],
            'edge_weight_p25': w_quantiles[1],
            'edge_weight_p50': w_quantiles[2],
            'edge_weight_p75': w_quantiles[3],
            'edge_weight_p90': w_quantiles[4],
        }
        records.append(record)

        logger.info(f"  {graph_type}: {record['n_edges']:,} edges, "
                     f"avg_deg={record['avg_degree']:.1f}, "
                     f"components={n_components}, "
                     f"giant={record['giant_component_pct']:.1f}%, "
                     f"isolated={isolated}")

    df_new = pd.DataFrame(records)
    if append and os.path.exists(output_path):
        try:
            df_old = pd.read_csv(output_path)
            # Legacy rows predate the 'reduction' column — derive it from pca_dim
            # so different reductions sharing a numeric dim don't collide.
            if 'reduction' not in df_old.columns and 'pca_dim' in df_old.columns:
                df_old['reduction'] = 'pca' + df_old['pca_dim'].astype(int).astype(str)
            keys = ['graph_type', 'k', 'reduction']
            # Convert keys in both dataframes to matching types
            for key in keys:
                if key in df_old.columns and key in df_new.columns:
                    df_old[key] = df_old[key].astype(df_new[key].dtype)
            df_old = df_old.set_index(keys)
            df_new_idx = df_new.set_index(keys)
            df_merged = df_new_idx.combine_first(df_old).reset_index()
            df_merged.to_csv(output_path, index=False)
            logger.info(f"  Merged and saved graph stats to: {output_path}")
            return df_merged
        except Exception as e:
            logger.warning(f"Failed to merge graph stats, overwriting: {e}")

    df_new.to_csv(output_path, index=False)
    logger.info(f"  Saved: {output_path}")
    return df_new


def run(k=None, graph_types=None):
    logger.info("=" * 60)
    logger.info("STEP 5: Graph Construction")
    logger.info("=" * 60)

    t0 = time.time()

    tag = config.active_reduction_tag()
    if k is None:
        k = config.REF_K if config.lean_comparison() else config.KNN_DEFAULT_K
    if graph_types is None:
        # reference-only / lean runs build ONLY the reference graph type — the
        # other three are the graph-perturbation axis of the full grid, not
        # something the single-config sweeps consume.
        graph_types = ([config.REF_GRAPH]
                       if (config.lean_comparison() or config.reference_only())
                       else config.GRAPH_TYPES)
    elif isinstance(graph_types, str):
        graph_types = [graph_types]

    # Load kNN results
    neighbors_path = config.knn_neighbors_path_tag(tag, k)
    distances_path = config.knn_distances_path_tag(tag, k)

    logger.info(f"Loading kNN results: k={k}, reduction={tag}")
    neighbors = np.load(neighbors_path, mmap_mode="r")
    distances = np.load(distances_path, mmap_mode="r")
    n = neighbors.shape[0]
    logger.info(f"  {n:,} nodes, k={k}")

    # Input fingerprint (B3 checkpoint safety): recorded per graph in a
    # .inputs.json sidecar, verified on every resume.
    input_fp = config.pt_set_fingerprint([neighbors_path, distances_path])

    # Build + stats one graph AT A TIME (stats-then-del): the legacy path kept
    # all four k=100 graphs resident (~66 GB at v1 scale; far worse at v2).
    logger.info("\n--- Graph Construction + Statistics (one graph at a time) ---")
    for graph_type in graph_types:
        graph_file = config.graph_path_tag(graph_type, k, tag)
        sidecar = graph_file + ".inputs.json"

        if os.path.exists(graph_file):
            recorded = None
            if os.path.exists(sidecar):
                try:
                    with open(sidecar) as f:
                        recorded = json.load(f).get("input_fingerprint")
                except Exception:
                    recorded = None
            config.check_input_fingerprint(
                recorded, input_fp,
                f"s05 graph {graph_type} k={k} tag={tag}", log=logger,
                rebuild_hint=f"delete {os.path.basename(graph_file)} (+ sidecar) "
                             f"and downstream leiden/hdbscan artifacts")
            if _stats_row_exists(graph_type, k, tag):
                logger.info(f"  [CHECKPOINT] {graph_type} graph + stats row exist")
                continue
            logger.info(f"  [CHECKPOINT] {graph_type} graph exists — loading "
                        f"only to fill its missing stats row")
            graph = sparse.load_npz(graph_file)
        else:
            logger.info(f"  Building {graph_type} kNN graph (k={k})...")
            t1 = time.time()
            graph = _construct_graph(neighbors, distances, n, k, graph_type)
            logger.info(f"    {graph_type} graph: {graph.nnz:,} stored edges "
                        f"in {time.time()-t1:.0f}s")
            # Save atomically. Use an uncompressed NPZ to avoid the large
            # transient memory/CPU spike from ZIP deflate on billion-entry
            # sparse matrices.
            tmp_graph_file = graph_file + ".tmp"
            sparse.save_npz(tmp_graph_file, graph, compressed=False)
            os.replace(tmp_graph_file + ".npz", graph_file)
            with open(sidecar + ".tmp", "w") as f:
                json.dump({
                    "input_fingerprint": input_fp,
                    "inputs": [os.path.basename(neighbors_path),
                               os.path.basename(distances_path)],
                    "variant": config.VARIANT,
                    "tag": tag, "k": int(k), "graph_type": graph_type,
                }, f, indent=2)
            os.replace(sidecar + ".tmp", sidecar)
            logger.info(f"    Saved: {graph_file}")

        _compute_graph_stats({graph_type: graph}, k, tag)
        del graph
        gc.collect()

    del neighbors, distances

    elapsed = time.time() - t0
    logger.info(f"\nGraph construction complete in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 05: Graph Construction")
    parser.add_argument("--k", type=int, default=None, help="k value for kNN graph")
    parser.add_argument("--graph-types", nargs="+", default=None,
                        help="Graph types to construct (symmetric, mutual, snn_jaccard, mutual_snn_jaccard)")
    parser.add_argument("--selftest", action="store_true",
                        help="validate the streaming builder against the legacy "
                             "scipy construction on synthetic kNN arrays and exit")
    args = parser.parse_args()

    if args.selftest:
        selftest()
    else:
        run(k=args.k, graph_types=args.graph_types)

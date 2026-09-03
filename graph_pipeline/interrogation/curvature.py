#!/usr/bin/env python
"""interrogation.curvature — Forman / Ollivier-Ricci edge curvature (Tier-1 #3).

On the EXISTING s04 kNN / s05 snn_jaccard graphs (no new embedding pass): negative-
curvature edges are boundaries/necks on a continuum; per-image mean incident curvature
is a "boundary-sharpness" field (complements the s16 variogram edge field) and tells
which Leiden cuts sit on a real geometric neck vs an arbitrary gradient slice.

* **Forman-Ricci** — O(E), exact, streamed, ALL backbones. Degree form
  F(e) = 4 − deg(u) − deg(v); AUGMENTED form F#(e) = 4 − deg(u) − deg(v) + 3·t(e)
  (t = triangles through e) on request — the augmented form is what separates
  clique-interior edges (positive) from bridges (very negative); triangles are exact
  and computed per-edge from sorted adjacency intersections (sampled at scale).
  **int64 edge indices throughout** (k=200 @ 13.8M = 2.76e9 > int31 — the B11 guard).
* **Ollivier-Ricci** — on a seeded EDGE SAMPLE. W1 between the α-lazy uniform kNN
  neighborhood measures, ground metric = embedding distances (euclid-from-cosine).
  Uses POT (`ot.emd2`) when installed; otherwise an exact Hungarian fallback
  (linear_sum_assignment IS optimal transport for uniform equal-size marginals).

Outputs: <outputs>/interrogation/curvature_{tag}_k{k}.json (+ per-node field npy via
--node-field). Never touches the canonical clustering. CPU-only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:
    from . import io as iio
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore


def _have_pot():
    try:
        import ot  # noqa: F401
        return True
    except Exception:
        return False


# Above this many DIRECTED kNN edges (n*k) the scipy route is memory-unsafe:
# csr_from_knn's A + A.T peaks at ~36 B/directed edge and forman_edges' triu-COO
# + astype copies + float64 fancy-index intermediates add ~60 B/edge more —
# ~122 GB / ~200 GB at 16.97M x k=200 (3.39e9 edges; ~100 GB already at 13.8M
# k=200). The streamed union-edge path below peaks at ~16 B/directed edge
# (~55 GB at 17M k=200). Override via CURVATURE_LEAN_MIN_EDGES.
LEAN_MIN_EDGES = int(os.environ.get("CURVATURE_LEAN_MIN_EDGES", 600_000_000))


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------
def csr_from_knn(neighbors, sym: bool = True):
    """CSR adjacency (unweighted) from a (n, k) neighbor array — int64 indices.

    sym=True takes the symmetric union A | A.T (the s05 'symmetric' convention)."""
    from scipy import sparse
    nbrs = np.asarray(neighbors)
    n, k = nbrs.shape
    indptr = np.arange(0, (n + 1) * k, k, dtype=np.int64)
    indices = nbrs.astype(np.int64).ravel()
    if indices.min() < 0 or indices.max() >= n:
        raise ValueError("neighbor id out of range — stale kNN; refusing")
    A = sparse.csr_matrix((np.ones(len(indices), dtype=np.int8), indices, indptr),
                          shape=(n, n))
    if sym:
        A = (A + A.T).tocsr()
    A.data[:] = 1
    A.setdiag(0)
    A.eliminate_zeros()
    A.indices = A.indices.astype(np.int64)
    A.indptr = A.indptr.astype(np.int64)
    return A


# ---------------------------------------------------------------------------
# Streamed union-edge path (no scipy graph materialization; B11 17M scale)
# ---------------------------------------------------------------------------
def union_edges_from_knn(neighbors, chunk: int = 2_000_000):
    """Sorted unique undirected edges (u < v, lexicographic) of the symmetric
    kNN union, streamed from a (n, k) neighbor array/mmap. int64 throughout.

    Peak RAM ~16 B per directed edge (one int64 key array sorted IN PLACE plus
    the dedup outputs) vs ~36+ B/edge for the scipy A + A.T route — this is the
    path that keeps 16.97M x k=200 (3.39e9 directed edges) under ~60 GB."""
    n, k = neighbors.shape
    n64 = np.int64(n)
    keys = np.empty(n * k, dtype=np.int64)
    pos = 0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        blk = np.asarray(neighbors[s:e], dtype=np.int64)
        if blk.size and (blk.min() < 0 or blk.max() >= n):
            raise ValueError("neighbor id out of range — stale kNN; refusing")
        rows = np.repeat(np.arange(s, e, dtype=np.int64), k)
        cols = blk.reshape(-1)
        lo = np.minimum(rows, cols)
        hi = np.maximum(rows, cols)
        kk = (lo * n64 + hi)[lo != hi]          # drop self edges
        keys[pos:pos + len(kk)] = kk
        pos += len(kk)
    keys = keys[:pos]
    keys.sort()                                  # in-place: no extra copy
    if len(keys):
        m = np.empty(len(keys), dtype=bool)
        m[0] = True
        np.not_equal(keys[1:], keys[:-1], out=m[1:])
        keys = keys[m]
        del m
    u = np.empty(len(keys), np.int64)
    step = 200_000_000
    for s in range(0, len(keys), step):
        e = min(s + step, len(keys))
        np.floor_divide(keys[s:e], n64, out=u[s:e])
        keys[s:e] -= u[s:e] * n64            # v derived IN PLACE of the keys
    return u, keys


def degrees_from_edges(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.bincount(u, minlength=n) + np.bincount(v, minlength=n)


def forman_F_from_deg(deg: np.ndarray, u: np.ndarray, v: np.ndarray,
                      chunk: int = 200_000_000) -> np.ndarray:
    """Degree-form Forman for the given edges, chunked (no billion-row float64
    intermediates)."""
    F = np.empty(len(u), np.float32)
    for s in range(0, len(u), chunk):
        e = min(s + chunk, len(u))
        F[s:e] = 4.0 - deg[u[s:e]] - deg[v[s:e]]
    return F


def node_field_from_edges(n: int, u: np.ndarray, v: np.ndarray, F: np.ndarray,
                          chunk: int = 200_000_000) -> np.ndarray:
    """Per-node mean incident curvature via chunked weighted bincounts
    (np.add.at over billions of indices is pathologically slow)."""
    s_acc = np.zeros(n, np.float64)
    c_acc = np.zeros(n, np.int64)
    for s in range(0, len(u), chunk):
        e = min(s + chunk, len(u))
        w = F[s:e].astype(np.float64)
        s_acc += np.bincount(u[s:e], weights=w, minlength=n)
        s_acc += np.bincount(v[s:e], weights=w, minlength=n)
        c_acc += np.bincount(u[s:e], minlength=n)
        c_acc += np.bincount(v[s:e], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c_acc > 0, s_acc / c_acc, np.nan)


def triangles_for_edges(u: np.ndarray, v: np.ndarray, n: int,
                        ea: np.ndarray, eb: np.ndarray,
                        chunk: int = 200_000_000) -> np.ndarray:
    """Exact t(e) = |N(a) ∩ N(b)| in the undirected union graph for the sampled
    edges (ea, eb), WITHOUT building the full adjacency.

    Out-neighbors ({y > x}) come from the (u, v)-sorted edge list via indptr
    slices; in-neighbors ({y < x}) from ONE chunked scan of v restricted to the
    sampled endpoints. The two ranges are disjoint (y < x < y'), so each node's
    neighbor list is their sorted concatenation."""
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(u, minlength=n), out=indptr[1:])
    nodes = np.unique(np.concatenate([ea, eb]))
    want = np.zeros(n, bool)
    want[nodes] = True
    parts_v, parts_u = [], []
    for s in range(0, len(v), chunk):
        e = min(s + chunk, len(v))
        m = want[v[s:e]]
        if m.any():
            parts_v.append(v[s:e][m])
            parts_u.append(u[s:e][m])
    if parts_v:
        vv = np.concatenate(parts_v)
        uu = np.concatenate(parts_u)
        o = np.argsort(vv, kind="stable")       # keeps u ascending within a v
        vv, uu = vv[o], uu[o]
    else:
        vv = uu = np.empty(0, np.int64)

    def nbrs(x):
        out_nb = v[indptr[x]:indptr[x + 1]]
        lo = np.searchsorted(vv, x, "left")
        hi = np.searchsorted(vv, x, "right")
        in_nb = uu[lo:hi]
        return np.concatenate([in_nb, out_nb]) if len(in_nb) else out_nb

    tri = np.empty(len(ea), np.int64)
    for i in range(len(ea)):
        na = nbrs(int(ea[i]))
        nb_ = nbrs(int(eb[i]))
        tri[i] = len(np.intersect1d(na, nb_, assume_unique=True))
    return tri


# ---------------------------------------------------------------------------
# Forman-Ricci (O(E), int64)
# ---------------------------------------------------------------------------
def forman_edges(A, augmented: bool = False, edge_sample: np.ndarray | None = None):
    """Per-edge Forman curvature for the upper-triangular edges of CSR adjacency A.

    Returns (u, v, F) int64/int64/float32 arrays. augmented adds +3*t(e) with exact
    per-edge triangle counts (sorted-adjacency intersection; restrict via edge_sample —
    indices into the upper-tri edge list — at full scale)."""
    from scipy import sparse
    A = A.tocsr()
    n = A.shape[0]
    deg = np.diff(A.indptr).astype(np.int64)
    coo = sparse.triu(A, k=1).tocoo()
    u = coo.row.astype(np.int64)
    v = coo.col.astype(np.int64)
    if edge_sample is not None:
        u, v = u[edge_sample], v[edge_sample]
    F = (4.0 - deg[u] - deg[v]).astype(np.float32)
    if augmented:
        indptr, indices = A.indptr, A.indices
        # adjacency rows are sorted in canonical CSR; ensure it once
        if not A.has_sorted_indices:
            A.sort_indices()
            indptr, indices = A.indptr, A.indices
        tri = np.empty(len(u), dtype=np.int64)
        for i in range(len(u)):
            au = indices[indptr[u[i]]:indptr[u[i] + 1]]
            av = indices[indptr[v[i]]:indptr[v[i] + 1]]
            tri[i] = len(np.intersect1d(au, av, assume_unique=True))
        F = F + 3.0 * tri
    return u, v, F


def node_curvature_field(n: int, u: np.ndarray, v: np.ndarray, F: np.ndarray):
    """Per-node mean incident edge curvature (the boundary-sharpness field)."""
    s = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.int64)
    np.add.at(s, u, F)
    np.add.at(s, v, F)
    np.add.at(c, u, 1)
    np.add.at(c, v, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


# ---------------------------------------------------------------------------
# Ollivier-Ricci on sampled edges
# ---------------------------------------------------------------------------
def _w1_uniform(cost: np.ndarray) -> float:
    """Exact W1 between uniform measures. POT when available; Hungarian fallback is
    EXACT for equal-size uniform marginals (Birkhoff: an extreme point of the
    transport polytope is a permutation)."""
    if _have_pot():
        import ot
        a = np.full(cost.shape[0], 1.0 / cost.shape[0])
        b = np.full(cost.shape[1], 1.0 / cost.shape[1])
        return float(ot.emd2(a, b, cost))
    if cost.shape[0] != cost.shape[1]:
        raise RuntimeError("Hungarian OT fallback needs equal-size supports "
                           "(install POT for the general case)")
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(cost)
    return float(cost[ri, ci].mean())


def ollivier_edges(X: np.ndarray, neighbors: np.ndarray, edges: np.ndarray,
                   m_support: int = 15, alpha: float = 0.5) -> np.ndarray:
    """kappa(u,v) = 1 − W1(mu_u, mu_v)/d(u,v) for the given (E,2) edge list.

    mu_x = alpha-lazy uniform over x's first m_support kNN (self excluded); the lazy
    mass at the node itself contributes via the (1-alpha) neighborhood pair transported
    at ground cost — implemented by prepending the node to its own support with mass
    folded in uniformly (standard discrete ORC approximation on kNN graphs).
    Ground metric: euclid-from-cosine on the (already L2-normed) rows of X."""
    Xn = np.asarray(X, dtype=np.float32)
    Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)

    def support(i):
        nb = neighbors[i, :m_support].astype(np.int64)
        return np.concatenate([[i], nb])

    kappas = np.empty(len(edges), dtype=np.float64)
    for e, (a, b) in enumerate(edges):
        sa, sb = support(int(a)), support(int(b))
        d_ab = float(np.sqrt(max(0.0, 2.0 - 2.0 * float(Xn[int(a)] @ Xn[int(b)]))))
        if d_ab <= 1e-9:
            kappas[e] = 0.0
            continue
        S = Xn[sa] @ Xn[sb].T
        cost = np.sqrt(np.maximum(2.0 - 2.0 * S, 0.0))
        # alpha-lazy: node keeps alpha mass; neighbors share (1-alpha). With equal
        # support sizes we realize it as a mixture of two equal-size uniform plans:
        # the node-to-node move (cost d_ab * alpha) + neighborhood W1 * (1-alpha).
        w1_nb = _w1_uniform(cost[1:, 1:])
        w1 = alpha * cost[0, 0] + (1.0 - alpha) * w1_nb
        kappas[e] = 1.0 - w1 / d_ab
    return kappas


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(args) -> int:
    variant = args.variant
    tag = args.tag or iio.native_tag(variant)
    rng = np.random.default_rng(0)
    edge_sample = None
    lean_min = getattr(args, "lean_min_edges", LEAN_MIN_EDGES)

    # Scale gate FIRST: above lean_min directed kNN edges the scipy route
    # (A + A.T, triu-COO, astype copies) materializes >100 GB (~122 GB at
    # 16.97M x k=200) — stream the union-edge path instead.
    nbrs_peek = None
    try:
        nbrs_peek, _ = iio.knn_arrays(variant, k=args.k, tag=tag)
    except FileNotFoundError:
        pass
    lean = (nbrs_peek is not None
            and nbrs_peek.shape[0] * nbrs_peek.shape[1] > lean_min)

    if lean:
        n = nbrs_peek.shape[0]
        print(f"[curvature] {n:,} x k={nbrs_peek.shape[1]} = "
              f"{n * nbrs_peek.shape[1]:,} directed edges > {lean_min:,} — "
              f"streamed union-edge path (scipy route would exceed RAM)", flush=True)
        eu, ev = union_edges_from_knn(nbrs_peek)
        src = "kNN symmetric union (streamed lean)"
        n_edges = len(eu)
        print(f"[curvature] {variant}/{tag} {src}: n={n:,} edges={n_edges:,}",
              flush=True)
        deg = degrees_from_edges(n, eu, ev)
        if args.augmented and n_edges > args.max_augmented_edges:
            edge_sample = np.sort(rng.choice(n_edges, size=args.max_augmented_edges,
                                             replace=False))
        if edge_sample is not None:
            u, v = eu[edge_sample], ev[edge_sample]
        else:
            u, v = eu, ev
        F = forman_F_from_deg(deg, u, v)
        if args.augmented:
            F = (F + 3.0 * triangles_for_edges(eu, ev, n, u, v)).astype(np.float32)
        node_field = None
        if args.node_field and edge_sample is None:
            node_field = node_field_from_edges(n, u, v, F)
    else:
        try:
            A = iio.graph_csr(variant, args.graph_type, args.k, tag)
            src = f"s05 {args.graph_type} graph"
            A.data[:] = 1  # curvature here is combinatorial; weights not used
        except FileNotFoundError:
            nbrs, _ = iio.knn_arrays(variant, k=args.k, tag=tag)
            print("[curvature] s05 graph absent (post-s06 deletion) — building the "
                  "symmetric-union kNN adjacency", flush=True)
            A = csr_from_knn(nbrs)
            src = "kNN symmetric union"
        if A.nnz > 2 * lean_min:
            raise RuntimeError(
                f"loaded graph has {A.nnz:,} stored entries > 2x lean gate "
                f"{lean_min:,} — the in-RAM Forman route would exceed host memory; "
                f"make the s04 kNN arrays available so the streamed lean path runs "
                f"(or raise CURVATURE_LEAN_MIN_EDGES deliberately)")
        n = A.shape[0]
        n_edges = A.nnz // 2
        print(f"[curvature] {variant}/{tag} {src}: n={n:,} edges={n_edges:,}",
              flush=True)
        if args.augmented and n_edges > args.max_augmented_edges:
            edge_sample = np.sort(rng.choice(n_edges, size=args.max_augmented_edges,
                                             replace=False))
        u, v, F = forman_edges(A, augmented=args.augmented, edge_sample=edge_sample)
        node_field = None
        if args.node_field and edge_sample is None:
            node_field = node_curvature_field(n, u, v, F)
    res = {"variant": variant, "tag": tag, "graph": src, "k": args.k,
           "n_nodes": int(n), "n_edges_undirected": int(n_edges),
           "forman": {"augmented": bool(args.augmented),
                      "n_edges_scored": int(len(F)),
                      "mean": float(F.mean()), "median": float(np.median(F)),
                      "q05": float(np.quantile(F, 0.05)),
                      "q95": float(np.quantile(F, 0.95)),
                      "frac_negative": float((F < 0).mean())}}
    if node_field is not None:
        d = os.path.join(iio.out_dir(variant), "interrogation")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"forman_node_field_{tag}_k{args.k}.npy"),
                node_field.astype(np.float32))
        res["node_field"] = f"forman_node_field_{tag}_k{args.k}.npy"

    if args.ollivier_sample_rows > 0:
        emb = iio.embeddings_mmap(variant)
        idx = np.sort(rng.choice(emb.shape[0], size=args.ollivier_sample_rows,
                                 replace=False))
        X = np.asarray(emb[idx], dtype=np.float32)
        import faiss
        Xn = X.copy()
        faiss.normalize_L2(Xn)
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(Xn)
        m = args.ollivier_support
        _, nn = index.search(Xn, m + 1)
        nn = nn[:, 1:]
        Asub = csr_from_knn(nn)
        us, vs, _ = forman_edges(Asub)
        take = rng.choice(len(us), size=min(args.ollivier_edges or 5000, len(us)),
                          replace=False)
        edges = np.stack([us[take], vs[take]], axis=1)
        kap = ollivier_edges(X, nn, edges, m_support=m)
        res["ollivier"] = {"backend": "POT" if _have_pot() else "hungarian-fallback",
                           "n_rows": int(len(idx)), "n_edges": int(len(edges)),
                           "support": m, "mean": float(kap.mean()),
                           "median": float(np.median(kap)),
                           "q05": float(np.quantile(kap, 0.05)),
                           "frac_negative": float((kap < 0).mean())}

    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"curvature_{tag}_k{args.k}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[curvature] wrote {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _two_cliques_bridge(m=10):
    """Adjacency: two K_m cliques joined by ONE bridge edge (0 .. m-1 | m .. 2m-1)."""
    from scipy import sparse
    n = 2 * m
    A = np.zeros((n, n), dtype=np.int8)
    A[:m, :m] = 1
    A[m:, m:] = 1
    np.fill_diagonal(A, 0)
    A[m - 1, m] = A[m, m - 1] = 1  # the bridge
    return sparse.csr_matrix(A)


def _selftest() -> int:
    print("[selftest] curvature.py")
    m = 10
    A = _two_cliques_bridge(m)
    u, v, F = forman_edges(A, augmented=True)
    assert u.dtype == np.int64 and v.dtype == np.int64
    bridge = np.flatnonzero((u == m - 1) & (v == m))
    assert len(bridge) == 1
    others = np.setdiff1d(np.arange(len(F)), bridge)
    assert F[bridge[0]] == F.min(), "bridge must be the most negative augmented-Forman edge"
    assert F[bridge[0]] < 0 < np.median(F[others]), (F[bridge[0]], np.median(F[others]))
    # node field: the two bridge endpoints are the most negative nodes
    field = node_curvature_field(A.shape[0], u, v, F)
    worst2 = np.argsort(field)[:2]
    assert set(worst2.tolist()) == {m - 1, m}, worst2

    # csr_from_knn: symmetric union, int64, no self loops
    rng = np.random.default_rng(0)
    nbrs = rng.integers(0, 50, size=(50, 5))
    Ak = csr_from_knn(nbrs)
    assert (Ak != Ak.T).nnz == 0 and Ak.diagonal().sum() == 0
    assert Ak.indices.dtype == np.int64 and Ak.indptr.dtype == np.int64
    try:
        csr_from_knn(np.array([[0, 99]]))
        raise AssertionError("out-of-range kNN id did not raise")
    except ValueError:
        pass

    # streamed lean path == scipy path (edges, degree-form F, augmented F,
    # node field) on a random kNN fixture
    nbrs2 = rng.integers(0, 300, size=(300, 7))
    A2 = csr_from_knn(nbrs2)
    u1, v1, F1 = forman_edges(A2)
    eu, ev = union_edges_from_knn(nbrs2, chunk=37)   # odd chunk exercises seams
    assert eu.dtype == np.int64 and ev.dtype == np.int64
    # scipy COO row-major order need not be column-sorted — compare via edge key
    o1 = np.argsort(u1 * A2.shape[0] + v1)
    assert np.array_equal(eu, u1[o1]) and np.array_equal(ev, v1[o1]), \
        "lean union edge set != scipy triu edge set"
    deg2 = degrees_from_edges(A2.shape[0], eu, ev)
    F2 = forman_F_from_deg(deg2, eu, ev, chunk=101)
    assert np.allclose(F1[o1], F2), "lean degree-form Forman != scipy"
    _, _, F1a = forman_edges(A2, augmented=True)
    tri2 = triangles_for_edges(eu, ev, A2.shape[0], eu, ev, chunk=53)
    assert np.allclose(F1a[o1], F2 + 3.0 * tri2), "lean augmented Forman != scipy"
    nf1 = node_curvature_field(A2.shape[0], u1, v1, F1)
    nf2 = node_field_from_edges(A2.shape[0], eu, ev, F2, chunk=97)
    assert np.allclose(nf1, nf2, equal_nan=True), "lean node field != scipy"
    # sampled-edge triangle lookup (subset of endpoints) matches too
    take = rng.choice(len(eu), size=25, replace=False)
    tri_s = triangles_for_edges(eu, ev, A2.shape[0], eu[take], ev[take])
    assert np.array_equal(tri_s, tri2[take])
    try:
        union_edges_from_knn(np.array([[0, 99]]))
        raise AssertionError("lean out-of-range kNN id did not raise")
    except ValueError:
        pass
    print("[selftest] lean streamed path == scipy path PASS "
          f"({len(eu)} union edges)")

    # Ollivier: two Gaussian blobs on the sphere joined by kNN — bridge edges (cross-
    # blob) carry lower kappa than within-blob edges. Hungarian fallback path (POT
    # optional in this env).
    n_half, D = 150, 16
    c1 = np.zeros(D); c1[0] = 1.0
    c2 = np.zeros(D); c2[1] = 1.0
    X = np.concatenate([c1 + 0.12 * rng.standard_normal((n_half, D)),
                        c2 + 0.12 * rng.standard_normal((n_half, D))])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    d2 = 2.0 - 2.0 * (X @ X.T)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :8]
    # force a cross edge by wiring the closest cross pair
    cross_pairs = [(int(np.argmin(d2[:n_half, n_half:]) // n_half),
                    n_half + int(np.argmin(d2[:n_half, n_half:]) % n_half))]
    edges_within = np.array([[i, int(nn[i, 0])] for i in range(0, n_half, 10)])
    edges_cross = np.array(cross_pairs)
    kap_w = ollivier_edges(X, nn, edges_within, m_support=8)
    kap_c = ollivier_edges(X, nn, edges_cross, m_support=8)
    assert kap_c.mean() < kap_w.mean(), (kap_c.mean(), kap_w.mean())
    assert kap_c.min() < 0, f"cross-blob neck should read negative kappa: {kap_c}"
    print(f"[selftest] curvature.py OK (bridge F#={F[bridge[0]]:.0f} vs median "
          f"{np.median(F[others]):.0f}; ORC within {kap_w.mean():.2f} vs "
          f"cross {kap_c.mean():.2f}; backend "
          f"{'POT' if _have_pot() else 'hungarian-fallback'})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--graph-type", default="snn_jaccard")
    ap.add_argument("--augmented", action="store_true",
                    help="augmented Forman (+3*triangles); sampled above "
                         "--max-augmented-edges")
    ap.add_argument("--max-augmented-edges", type=int, default=2_000_000)
    ap.add_argument("--lean-min-edges", type=int, default=LEAN_MIN_EDGES,
                    help="directed-kNN-edge count above which the streamed "
                         "union-edge path replaces the scipy graph route "
                         "(env CURVATURE_LEAN_MIN_EDGES)")
    ap.add_argument("--node-field", action="store_true",
                    help="write the per-node mean-curvature field npy")
    ap.add_argument("--ollivier-edges", type=int, default=5000,
                    help="edges scored within the Ollivier row sample")
    ap.add_argument("--ollivier-sample-rows", type=int, default=0,
                    help="self-contained row sample for the Ollivier audit (e.g. 50000); "
                         "0 = skip Ollivier (Forman is the full-graph instrument)")
    ap.add_argument("--ollivier-support", type=int, default=15)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

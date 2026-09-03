#!/usr/bin/env python
"""interrogation.topology — higher persistent homology (H1/H2) + Mapper (Tier-3 #8).

Complements the full-data s07i H0 (connected components only): H1 loops could be
CYCLIC gradients (e.g. closed elevation/season bands), H2 voids a FORBIDDEN landscape
combination — structure invisible to clustering and to H0. Because H1/H2 are
combinatorially explosive they run on LANDMARK subsamples (maxmin/farthest-point
landmarks over a seeded row sample; cosine distance on the L2-normed embeddings),
never full-data — this is a deliberate contrast with the s07i contract and is labeled
as such in the outputs.

Backends (dep-guarded): ripser -> gudhi -> a built-in Z/2 Vietoris-Rips boundary-matrix
reduction (H0/H1 only, small landmark sets) so the module degrades gracefully instead
of dying on the missing dep. H2 REQUIRES ripser or gudhi (the builtin refuses, loudly).
Persistence-image summaries (Adams et al. 2017) are computed per homology dimension.

Also: a Mapper-graph builder — sklearn-only cover+cluster implementation (PCA lens,
overlapping interval cover, per-cell single-linkage clustering; nodes = cell-clusters,
edges = shared samples) with graph invariants (components, independent cycles).

RUN-ON-V2 GATE: Tier-3 runs on the corrected embeddings (v1 topology would summarize
crop-artifact geometry); v1 variants are REFUSED unless --allow-v1-diagnostic.

CLI: `summary` (landmark persistence + persistence images) · `mapper` ·
--selftest (synthetic circle: H1 = 1; two blobs: H0 = 2; CPU, seconds).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import itertools
import json

import numpy as np

try:  # package/script dual use
    from . import io as iio
    from .sae import require_v2_training_variant, _interro_dir
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore
    from sae import require_v2_training_variant, _interro_dir  # type: ignore

BUILTIN_MAX_N = 100  # pure-python reduction: C(n,3) triangles — keep landmark sets small


# ---------------------------------------------------------------------------
# Landmarks + distances
# ---------------------------------------------------------------------------
def maxmin_landmarks(X: np.ndarray, n_landmarks: int, seed: int = 0) -> np.ndarray:
    """Greedy farthest-point (maxmin) landmark indices under cosine distance."""
    Xn = np.asarray(X, dtype=np.float32)
    Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)
    n = len(Xn)
    n_landmarks = min(n_landmarks, n)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    picked = [first]
    mind = 1.0 - Xn @ Xn[first]
    for _ in range(n_landmarks - 1):
        nxt = int(np.argmax(mind))
        picked.append(nxt)
        mind = np.minimum(mind, 1.0 - Xn @ Xn[nxt])
    return np.asarray(picked, dtype=np.int64)


def cosine_dist_matrix(X: np.ndarray) -> np.ndarray:
    Xn = np.asarray(X, dtype=np.float64)
    Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)
    D = 1.0 - Xn @ Xn.T
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


# ---------------------------------------------------------------------------
# Persistence backends (dep-guarded)
# ---------------------------------------------------------------------------
def persistence_backend(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    try:
        import ripser  # noqa: F401
        return "ripser"
    except ImportError:
        pass
    try:
        import gudhi  # noqa: F401
        return "gudhi"
    except ImportError:
        pass
    return "builtin"


def vr_persistence(D: np.ndarray, maxdim: int = 1, thresh: float | None = None,
                   backend: str = "auto") -> dict:
    """{dim: [(birth, death), ...]} bars (death=inf for essential classes).

    backend='builtin' is the sklearn/numpy-only fallback: exact Z/2 boundary-matrix
    reduction, H0/H1 only, n <= BUILTIN_MAX_N."""
    D = np.asarray(D, dtype=np.float64)
    thresh = float(D.max()) if thresh is None else float(thresh)
    backend = persistence_backend(backend)
    if backend == "ripser":
        from ripser import ripser as _rips
        dgms = _rips(D, distance_matrix=True, maxdim=maxdim, thresh=thresh)["dgms"]
        return {dim: [(float(b), float(d)) for b, d in dg] for dim, dg in enumerate(dgms)}
    if backend == "gudhi":
        import gudhi
        st = gudhi.RipsComplex(distance_matrix=D, max_edge_length=thresh) \
            .create_simplex_tree(max_dimension=maxdim + 1)
        st.compute_persistence()
        out = {dim: [] for dim in range(maxdim + 1)}
        for dim in range(maxdim + 1):
            for b, d in st.persistence_intervals_in_dimension(dim):
                out[dim].append((float(b), float(d)))
        return out
    if maxdim > 1:
        raise RuntimeError(
            "H2 requires ripser or gudhi (neither importable) — the builtin Z/2 "
            "reduction stops at H1. Install ripser into baukultur_vpr or pass "
            "--maxdim 1.")
    return _vr_persistence_builtin(D, maxdim=maxdim, thresh=thresh)


def _vr_persistence_builtin(D: np.ndarray, maxdim: int = 1,
                            thresh: float | None = None) -> dict:
    """Exact Vietoris-Rips persistence over Z/2 by standard column reduction.

    Small-n only (all C(n,2) edges + C(n,3) triangles are enumerated)."""
    n = D.shape[0]
    if n > BUILTIN_MAX_N:
        raise ValueError(
            f"builtin persistence is capped at n={BUILTIN_MAX_N} landmarks (got {n}); "
            "reduce --landmarks or install ripser/gudhi")
    thresh = float(D.max()) if thresh is None else float(thresh)
    simplices = [(0.0, 0, (i,)) for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        if D[i, j] <= thresh:
            simplices.append((float(D[i, j]), 1, (i, j)))
    if maxdim >= 1:
        for i, j, k in itertools.combinations(range(n), 3):
            diam = max(D[i, j], D[i, k], D[j, k])
            if diam <= thresh:
                simplices.append((float(diam), 2, (i, j, k)))
    simplices.sort(key=lambda s: (s[0], s[1], s[2]))
    index = {s[2]: i for i, s in enumerate(simplices)}
    diams = [s[0] for s in simplices]
    dims = [s[1] for s in simplices]
    pivot_of = {}          # row -> column that has this pivot
    columns = {}           # column -> reduced boundary (set of row indices)
    pairs = []             # (birth_idx, death_idx)
    for jcol, (_, dim, verts) in enumerate(simplices):
        if dim == 0:
            continue
        bnd = set()
        for f in itertools.combinations(verts, dim):
            bnd ^= {index[f]}
        while bnd:
            low = max(bnd)
            other = pivot_of.get(low)
            if other is None:
                break
            bnd ^= columns[other]
        if bnd:
            low = max(bnd)
            pivot_of[low] = jcol
            columns[jcol] = bnd
            pairs.append((low, jcol))
    out = {dim: [] for dim in range(maxdim + 1)}
    paired = set()
    for birth, death in pairs:
        paired.add(birth); paired.add(death)
        d0 = dims[birth]
        if d0 <= maxdim and diams[death] > diams[birth]:
            out[d0].append((diams[birth], diams[death]))
    for i, (_, dim, _) in enumerate(simplices):
        # essential classes: positive simplices (never a death) that were never paired
        if dim <= maxdim and i not in paired and i not in columns:
            out[dim].append((diams[i], float("inf")))
    for dim in out:
        out[dim].sort()
    return out


# ---------------------------------------------------------------------------
# Bar summaries + persistence images
# ---------------------------------------------------------------------------
def significant_bars(bars, rel: float = 0.5) -> dict:
    """Signal/noise split of one dimension's bars: essential classes always count;
    finite bars count when persistence > rel * max finite persistence. Also reports a
    largest-relative-gap count (first big drop in sorted persistence)."""
    fin = [(b, d) for b, d in bars if np.isfinite(d) and d > b]
    ess = [(b, d) for b, d in bars if not np.isfinite(d)]
    pers = sorted((d - b for b, d in fin), reverse=True)
    n_rel = sum(1 for p in pers if pers and p > rel * pers[0])
    n_gap = 0
    if len(pers) >= 2:
        ratios = [pers[i] / max(pers[i + 1], 1e-15) for i in range(len(pers) - 1)]
        n_gap = int(np.argmax(ratios)) + 1
        if max(ratios) < 3.0:      # no convincing gap => don't claim signal bars
            n_gap = 0
    elif len(pers) == 1:
        n_gap = 1
    return {"n_essential": len(ess), "n_finite": len(fin),
            "n_significant_rel": int(n_rel), "n_significant_gap": int(n_gap),
            "n_significant_total_rel": len(ess) + int(n_rel),
            "top_bars": [(float(b), (float(d) if np.isfinite(d) else None))
                         for b, d in (ess + fin)[:10]],
            "max_persistence": float(pers[0]) if pers else 0.0}


def persistence_image(bars, res: int = 20, sigma: float | None = None,
                      bounds=None) -> np.ndarray:
    """(res, res) persistence image in (birth, persistence) coords, persistence-weighted
    Gaussian splat (Adams et al. 2017). Essential bars are clipped to the max finite
    death (standard practice for summaries)."""
    fin = [(b, d) for b, d in bars if d > b]
    if not fin:
        return np.zeros((res, res), dtype=np.float64)
    max_fin = max((d for _, d in fin if np.isfinite(d)), default=1.0)
    pts = np.array([(b, (d if np.isfinite(d) else max_fin) - b) for b, d in fin])
    if bounds is None:
        b_lo, b_hi = 0.0, max(pts[:, 0].max(), 1e-9)
        p_hi = max(pts[:, 1].max(), 1e-9)
    else:
        (b_lo, b_hi), p_hi = bounds
    sigma = sigma or max(b_hi - b_lo, p_hi) / res
    gb = np.linspace(b_lo, b_hi, res)
    gp = np.linspace(0, p_hi, res)
    BB, PP = np.meshgrid(gb, gp, indexing="xy")
    img = np.zeros((res, res), dtype=np.float64)
    for b, p in pts:
        img += p * np.exp(-((BB - b) ** 2 + (PP - p) ** 2) / (2 * sigma ** 2))
    return img


# ---------------------------------------------------------------------------
# Mapper (sklearn-only cover + cluster)
# ---------------------------------------------------------------------------
def mapper_graph(X: np.ndarray, lens: np.ndarray | None = None, n_intervals: int = 8,
                 overlap: float = 0.4, eps: float | None = None, min_pts: int = 2,
                 seed: int = 0) -> dict:
    """Mapper graph: overlapping-interval cover over a lens (default: 2-D PCA),
    single-linkage clustering inside each cover cell, nodes = cell-clusters, edges =
    shared samples. sklearn-only. Returns nodes/edges + graph invariants."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.decomposition import PCA
    X = np.asarray(X, dtype=np.float64)
    if lens is None:
        lens = PCA(n_components=min(2, X.shape[1]),
                   random_state=seed).fit_transform(X)
    lens = np.asarray(lens, dtype=np.float64)
    if lens.ndim == 1:
        lens = lens[:, None]
    if not (0.0 < overlap < 1.0):
        raise ValueError(f"overlap must be in (0,1), got {overlap}")
    if eps is None:
        # single-linkage threshold from the 1-NN spacing: mean + 4 sd covers the
        # worst gaps of a connected sample (too-tight eps shreds arcs into confetti)
        rng = np.random.default_rng(seed)
        m = min(len(X), 800)
        sub = X[rng.choice(len(X), m, replace=False)]
        d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
        nn = np.sqrt(np.partition(d2 + np.eye(m) * d2.max(), 1, axis=1)[:, 1])
        eps = float(nn.mean() + 4.0 * nn.std())
    # cover: per lens dim, n_intervals equal-width windows stretched by overlap
    axes = []
    for c in range(lens.shape[1]):
        lo, hi = lens[:, c].min(), lens[:, c].max()
        w = max((hi - lo) / n_intervals, 1e-12)
        centers = lo + w * (np.arange(n_intervals) + 0.5)
        half = w * (1 + overlap) / 2
        axes.append([(cc - half, cc + half) for cc in centers])
    nodes = []
    for cell in itertools.product(*axes):
        m = np.ones(len(X), dtype=bool)
        for c, (lo, hi) in enumerate(cell):
            m &= (lens[:, c] >= lo) & (lens[:, c] <= hi)
        idx = np.flatnonzero(m)
        if len(idx) < min_pts:
            continue
        if len(idx) == 1:
            labels = np.zeros(1, dtype=int)
        else:
            labels = AgglomerativeClustering(
                n_clusters=None, distance_threshold=eps,
                linkage="single").fit_predict(X[idx])
        for lab in np.unique(labels):
            members = idx[labels == lab]
            if len(members) >= min_pts:
                nodes.append(members)
    # de-duplicate identical member sets (overlapping cells reproduce whole clusters
    # verbatim, which would fabricate spurious 2-cycles)
    seen = {}
    for m_ in nodes:
        seen.setdefault(tuple(m_.tolist()), m_)
    nodes = list(seen.values())
    edges = []
    sets = [set(m.tolist()) for m in nodes]
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if sets[i] & sets[j]:
                edges.append((i, j))
    # invariants via union-find
    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    n_comp = len({find(i) for i in range(len(nodes))}) if nodes else 0
    n_cycles = len(edges) - len(nodes) + n_comp
    return {"nodes": [m.tolist() for m in nodes], "edges": edges,
            "n_nodes": len(nodes), "n_edges": len(edges),
            "n_components": n_comp, "n_independent_cycles": int(n_cycles),
            "eps": float(eps), "n_intervals": n_intervals, "overlap": overlap}


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------
def run_summary(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    backend = persistence_backend(args.backend)
    n_land = args.landmarks
    maxdim = args.maxdim
    if backend == "builtin":
        if maxdim > 1:
            print("[topology] NOTE: no ripser/gudhi — builtin backend caps at H1; "
                  "clamping --maxdim to 1 (install ripser for H2/voids)", flush=True)
            maxdim = 1
        if n_land > BUILTIN_MAX_N:
            print(f"[topology] NOTE: builtin backend caps landmarks at {BUILTIN_MAX_N} "
                  f"(asked {n_land})", flush=True)
            n_land = BUILTIN_MAX_N
    n, _ = iio.embeddings_shape(args.variant)
    rng = np.random.default_rng(args.seed)
    m = min(args.sample, n)
    idx = np.sort(rng.choice(n, size=m, replace=False)) if m < n else np.arange(n)
    X = iio.load_rows(args.variant, idx)
    print(f"[topology] summary: {args.variant}/{tag} sample {X.shape}, "
          f"{n_land} maxmin landmarks, backend={backend}, maxdim={maxdim}", flush=True)
    land = maxmin_landmarks(X, n_land, seed=args.seed)
    D = cosine_dist_matrix(X[land])
    bars = vr_persistence(D, maxdim=maxdim, backend=backend)
    report = {"variant": args.variant, "tag": tag, "backend": backend,
              "sample": int(m), "n_landmarks": int(len(land)), "maxdim": int(maxdim),
              "seed": args.seed, "distance": "cosine",
              "note": ("LANDMARK-subsample H1/H2 (deliberate contrast with the "
                       "full-data s07i H0 contract — H1/H2 are combinatorially "
                       "explosive); landmark H0 is reported for context only, s07i "
                       "remains the H0 instrument of record"),
              "dims": {}}
    d = _interro_dir(args.variant)
    stem = f"topology_{tag}{sfx}_l{len(land)}"
    imgs = {}
    for dim, dbars in bars.items():
        report["dims"][str(dim)] = significant_bars(dbars)
        imgs[str(dim)] = persistence_image(dbars, res=args.pi_res)
    np.savez(os.path.join(d, f"{stem}_persistence_images.npz"),
             **{f"H{k}": v for k, v in imgs.items()})
    report["persistence_images"] = os.path.join(d, f"{stem}_persistence_images.npz")
    out = os.path.join(d, f"{stem}_summary.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    h1 = report["dims"].get("1", {})
    print(f"[topology] wrote {out}: H1 significant (rel)="
          f"{h1.get('n_significant_rel')} gap={h1.get('n_significant_gap')}", flush=True)
    return 0


def run_mapper(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    n, _ = iio.embeddings_shape(args.variant)
    rng = np.random.default_rng(args.seed)
    m = min(args.sample, n)
    idx = np.sort(rng.choice(n, size=m, replace=False)) if m < n else np.arange(n)
    X = iio.load_rows(args.variant, idx)
    print(f"[topology] mapper: {args.variant}/{tag} sample {X.shape}", flush=True)
    g = mapper_graph(X, n_intervals=args.intervals, overlap=args.overlap,
                     seed=args.seed)
    g["rows"] = idx.tolist()  # node member indices are positions into this row list
    d = _interro_dir(args.variant)
    out = os.path.join(d, f"topology_{tag}{sfx}_mapper.json")
    with open(out, "w") as f:
        json.dump({"variant": args.variant, "tag": tag, **g}, f)
    print(f"[topology] wrote {out}: {g['n_nodes']} nodes / {g['n_edges']} edges / "
          f"{g['n_components']} components / {g['n_independent_cycles']} cycles",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest — circle (H1=1) + two blobs (H0=2), backend-independent
# ---------------------------------------------------------------------------
def _circle(n=400, noise=0.04, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    return np.stack([np.cos(t), np.sin(t)], 1) + noise * rng.standard_normal((n, 2))


def _two_blobs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n // 2, 2)) * 0.25 + [-2, 0]
    b = rng.standard_normal((n - n // 2, 2)) * 0.25 + [2, 0]
    return np.concatenate([a, b])


def _euclid_dist(X):
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d2, 0.0))


def _selftest() -> int:
    print("[selftest] topology.py")
    backend = persistence_backend()
    print(f"[selftest] available backend: {backend}")

    try:
        require_v2_training_variant("vith16plus")
        raise AssertionError("v1 variant did not raise")
    except RuntimeError:
        pass

    # --- circle: exactly one significant H1 loop (builtin path always exercised) ---
    Xc = _circle()
    land = maxmin_landmarks(np.pad(Xc, ((0, 0), (0, 1))), 60, seed=0)  # 3-D pad: cosine-safe
    Dc = _euclid_dist(Xc[land])
    bars = _vr_persistence_builtin(Dc, maxdim=1)
    h1 = significant_bars(bars[1])
    h0 = significant_bars(bars[0])
    print(f"[selftest] circle: H1 sig(rel)={h1['n_significant_rel']} "
          f"gap={h1['n_significant_gap']} maxpers={h1['max_persistence']:.3f}; "
          f"H0 essential={h0['n_essential']}")
    assert h1["n_significant_rel"] == 1, h1
    assert h1["n_significant_gap"] == 1, h1
    assert h0["n_essential"] == 1, h0  # one connected component

    # --- two blobs: H0 = 2 (1 essential + 1 long finite bar), no H1 loop ---
    Xb = _two_blobs()
    Db = _euclid_dist(Xb[maxmin_landmarks(np.pad(Xb, ((0, 0), (0, 1))), 60, seed=0)])
    bars_b = _vr_persistence_builtin(Db, maxdim=1)
    h0b = significant_bars(bars_b[0])
    h1b = significant_bars(bars_b[1])
    print(f"[selftest] blobs: H0 total(rel)={h0b['n_significant_total_rel']} "
          f"(essential {h0b['n_essential']} + finite-sig {h0b['n_significant_rel']}); "
          f"H1 sig={h1b['n_significant_rel']}")
    assert h0b["n_essential"] == 1 and h0b["n_significant_rel"] == 1, h0b   # => 2 components
    assert h0b["n_significant_gap"] == 1, h0b
    assert h1b["max_persistence"] < 0.5 * h1["max_persistence"], (h1b, h1)

    # cross-check against ripser/gudhi when importable
    if backend != "builtin":
        bars_x = vr_persistence(Dc, maxdim=1, backend=backend)
        h1x = significant_bars(bars_x[1])
        assert h1x["n_significant_rel"] == 1, (backend, h1x)
        print(f"[selftest] {backend} cross-check OK (circle H1=1)")
    else:
        print("[selftest] SKIP ripser/gudhi cross-check + H2 (neither importable; "
              "builtin covers H0/H1)")
    # H2 must refuse loudly on the builtin path
    try:
        _vr_persistence_builtin(Dc, maxdim=2)
    except (RuntimeError, ValueError):
        pass
    if backend == "builtin":
        try:
            vr_persistence(Dc, maxdim=2, backend="builtin")
            raise AssertionError("builtin H2 did not refuse")
        except RuntimeError as e:
            assert "ripser" in str(e)

    # --- persistence images ---
    img = persistence_image(bars[1], res=16)
    assert img.shape == (16, 16) and (img >= 0).all() and img.sum() > 0
    assert persistence_image([], res=16).sum() == 0

    # --- Mapper: circle carries a cycle; blobs split into two components ---
    gc = mapper_graph(Xc, n_intervals=6, overlap=0.5, seed=0)
    print(f"[selftest] mapper circle: {gc['n_nodes']} nodes, {gc['n_edges']} edges, "
          f"{gc['n_components']} comp, {gc['n_independent_cycles']} cycles")
    assert gc["n_components"] == 1 and gc["n_independent_cycles"] >= 1, gc
    gb = mapper_graph(Xb, n_intervals=6, overlap=0.5, seed=0)
    print(f"[selftest] mapper blobs: {gb['n_nodes']} nodes, {gb['n_components']} comp, "
          f"{gb['n_independent_cycles']} cycles")
    assert gb["n_components"] == 2, gb
    try:
        mapper_graph(Xc, overlap=1.5)
        raise AssertionError("bad overlap did not raise")
    except ValueError:
        pass

    print("[selftest] topology.py OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", nargs="?", default="summary", choices=["summary", "mapper"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-v1-diagnostic", action="store_true",
                    help="explicitly permit a v1 variant (diagnostic; _v1diag artifacts)")
    ap.add_argument("--sample", type=int, default=20_000,
                    help="seeded row sample the landmarks are drawn from")
    ap.add_argument("--landmarks", type=int, default=256,
                    help=f"maxmin landmarks (builtin backend caps at {BUILTIN_MAX_N})")
    ap.add_argument("--maxdim", type=int, default=2, choices=[1, 2])
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "ripser", "gudhi", "builtin"])
    ap.add_argument("--pi-res", type=int, default=20, help="persistence-image grid")
    ap.add_argument("--intervals", type=int, default=8, help="mapper cover intervals")
    ap.add_argument("--overlap", type=float, default=0.4, help="mapper cover overlap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return {"summary": run_summary, "mapper": run_mapper}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

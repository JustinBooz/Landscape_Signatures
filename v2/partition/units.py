#!/usr/bin/env python
"""units.py — place-unit geometry on the adaptive partition (ruling 2026-09-16: no 1-km lattice anywhere).

The s39 → s44–s49 chain never re-derives cells from coordinates after one binning step, but every spatial primitive
in it assumes an integer 1-km lattice: Chebyshev contiguity, variogram lags in cells, a Gaussian-random-field null by
circulant embedding on the lattice, torus shifts of class maps, uniform-window Gi* hotspots, 5/10-km blocks by index
division. `PartitionUnits` supplies the same primitives on the partition's cells (grid-aligned unions of quadtree
squares of many sizes):

  adjacency(queen=True)        exact shared-edge (rook) / shared-corner (queen) adjacency between cells of any size,
                               by quadtree ancestor lookup (each square asks its 4 / 8 neighbour keys; a larger
                               neighbour is found as an ancestor, a smaller one finds this square from its own side)
  contiguity(order)            (A + I)^order > 0 — the analogue of the Chebyshev-radius dilation
  variograms(F, rng)           per column: exponential variogram on centroid distances in METRES (s38.variogram)
  grf_draw(pars, rng)          exponential-covariance GRF simulated on a fine regular lattice (circulant embedding)
                               over the cells' bounding box, sampled at the cell centroids, + nugget
  blocks(block_m)              block id per cell = floor(centroid / block_m) (permutation / CV / n_eff blocks)
  shift(dx, dy)                torus shift by metres inside the cells' bounding box: index of the cell that contains
                               each shifted centroid (-1 where none) — class-map shifts against fixed fields
  band_weights(radius_m)       sparse binary weights within a centroid distance band incl. self (Gi* neighbourhood)
  owner_of_points(xy)          vectorised point → cell index lookup (searchsorted per level)
`LatticeUnits` wraps the old integer-lattice behaviour behind the same interface so a consumer can run both (the
1-km comparison layer stays on disk by ruling). Battery: `python units.py` (synthetic + the registered partition).
"""
from __future__ import annotations
import os, sys, time
import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from partition import Partition, X0, Y0, ROOT, MASK, _pack   # noqa: E402

DIRS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIRS8 = DIRS4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


class PartitionUnits:
    def __init__(self, cells, members=None):
        """cells: DataFrame with cell_id, cx, cy, size_m, members (list of square ids) — any subset of the partition
        (the s44 chain samples cells); members may be passed separately."""
        self.cells = cells.reset_index(drop=True); self.n = len(self.cells)
        self.cx = self.cells.cx.to_numpy(np.float64); self.cy = self.cells.cy.to_numpy(np.float64)
        mem = members if members is not None else self.cells.members
        sq, owner = [], []
        for i, m in enumerate(mem):
            sq.extend(int(v) for v in m); owner.extend([i] * len(m))
        self.sq = np.asarray(sq, np.int64); self.sq_owner = np.asarray(owner, np.int64)
        self.sq_level = (self.sq >> 56).astype(int)
        self._lv = {}
        for L in np.unique(self.sq_level):
            m = self.sq_level == L; o = np.argsort(self.sq[m])
            self._lv[int(L)] = (self.sq[m][o], self.sq_owner[m][o])
        self.levels = sorted(self._lv)
        self.bbox = (self.cx.min(), self.cx.max(), self.cy.min(), self.cy.max())

    def subset(self, idx):
        """a PartitionUnits over the cells at positions `idx` (same order as idx)."""
        idx = np.asarray(idx); return PartitionUnits(self.cells.iloc[idx].reset_index(drop=True))

    # ---------------------------------------------------------------- lookups
    def _owner_of_keys(self, level, ix, iy):
        """owner cell index of the square (level, ix, iy) or of the member square containing it (an ancestor); -1."""
        out = np.full(len(ix), -1, np.int64); todo = np.ones(len(ix), bool)
        for l in [L for L in self.levels if L <= level]:
            s = level - l; k = _pack(l, ix >> s, iy >> s)
            ids, own = self._lv[l]; p = np.searchsorted(ids, k); p = np.minimum(p, len(ids) - 1)
            hit = todo & (ids[p] == k); out[hit] = own[p[hit]]; todo &= ~hit
            if not todo.any():
                break
        return out

    def owner_of_points(self, xy):
        xy = np.asarray(xy, np.float64); out = np.full(len(xy), -1, np.int64); todo = np.ones(len(xy), bool)
        for l in self.levels:
            s = ROOT / 2 ** l
            k = _pack(l, np.floor((xy[:, 0] - X0) / s).astype(np.int64), np.floor((xy[:, 1] - Y0) / s).astype(np.int64))
            ids, own = self._lv[l]; p = np.minimum(np.searchsorted(ids, k), len(ids) - 1)
            hit = todo & (ids[p] == k); out[hit] = own[p[hit]]; todo &= ~hit
            if not todo.any():
                break
        return out

    # ---------------------------------------------------------------- adjacency
    def adjacency(self, queen=True):
        """symmetric sparse (n x n) binary adjacency; rook (shared edge) or queen (edge or corner)."""
        rows, cols = [], []
        ix_all = ((self.sq >> 28) & MASK).astype(np.int64); iy_all = (self.sq & MASK).astype(np.int64)
        for L in self.levels:
            m = self.sq_level == L; ix, iy, own = ix_all[m], iy_all[m], self.sq_owner[m]
            for dx, dy in (DIRS8 if queen else DIRS4):
                nb = self._owner_of_keys(L, ix + dx, iy + dy)
                ok = (nb >= 0) & (nb != own); rows.append(own[ok]); cols.append(nb[ok])
        r = np.concatenate(rows); c = np.concatenate(cols)
        A = sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(self.n, self.n))
        A = A.maximum(A.T); A.data[:] = 1.0; A.setdiag(0); A.eliminate_zeros()
        return A

    def contiguity(self, order=3, queen=True):
        """(A, qi, qj): A = (A1 + I)^order > 0 without the diagonal; (qi, qj) = first-order pairs (i < j)."""
        A1 = self.adjacency(queen)
        A = A1.copy() + sparse.eye(self.n, format="csr")
        M = A.copy()
        for _ in range(order - 1):
            M = (M @ A); M.data[:] = 1.0
        M.setdiag(0); M.eliminate_zeros(); M.data[:] = 1.0
        U = sparse.triu(A1, k=1).tocoo()
        return M.tocsr(), U.row.astype(np.int64), U.col.astype(np.int64)

    # ---------------------------------------------------------------- variograms + GRF null
    def variograms(self, F, rng, max_m=30_000.0, min_m=16.0, nlag=16, n_seeds=3000):
        """per column: (range parameter a [m], nugget c0, partial sill c1) of an exponential model on centroids."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "graph_pipeline"))
        import s38_environment_axes as S38
        xy = np.stack([self.cx, self.cy], 1)
        h, g, cnt = S38.variogram(xy, F, rng, n_seeds=n_seeds, max_m=max_m, min_m=min_m, nlag=nlag)
        pars = []
        for k in range(F.shape[1]):
            rng_, nug = S38.fit_exponential(h, g[:, k], cnt); var = float(F[:, k].var())
            if not np.isfinite(rng_) or not np.isfinite(nug):
                rng_, nug = 15_000.0, 0.5
            a = max(rng_ / 3.0, 100.0); c0 = min(max(nug, 0.0), 0.95) * var
            pars.append((a, c0, max(var - c0, 1e-9)))
        return np.asarray(pars), (h, g, cnt)

    GRF_SPACING_M = 150.0      # simulation lattice: finer than the median cell (256 m); at the median fitted range
                               # (~1.9 km) cells closer than 150 m share the smooth component — correlation 1 vs
                               # exp(-150/1900) = 0.92, a <= 8 % distortion — while the nugget stays per cell.
                               # (2026-09-16: keying the spacing on the SMALLEST fitted range put a 50 m national
                               # lattice — a 132 M-point FFT per axis per draw, ~30 h for 200 draws — on the real run.)

    def grf_draw(self, pars, rng, spacing=None):
        """exponential-covariance GRF per column, simulated by circulant embedding on a regular lattice of `spacing`
        metres (default GRF_SPACING_M) over the bounding box, sampled at the centroids + per-cell nugget."""
        sp = float(spacing or self.GRF_SPACING_M)
        x0, x1, y0, y1 = self.bbox; W = int((x1 - x0) / sp) + 2; H = int((y1 - y0) / sp) + 2
        P, Q = 2 * W, 2 * H
        ix = np.minimum(np.arange(P), P - np.arange(P)); iy = np.minimum(np.arange(Q), Q - np.arange(Q))
        h = np.sqrt(ix[:, None] ** 2 + iy[None, :] ** 2) * sp
        gi = np.clip(((self.cx - x0) / sp).astype(int), 0, W - 1); gj = np.clip(((self.cy - y0) / sp).astype(int), 0, H - 1)
        out = np.empty((self.n, len(pars)), np.float32)
        from scipy import fft as sfft                       # multi-threaded, same transform as np.fft (2026-09-16: the
        wk = max(1, min(8, os.cpu_count() or 1))            # single-threaded numpy FFT made a draw cost ~85 s at 35 axes)
        for k, (a, c0, c1) in enumerate(pars):
            lam = sfft.fft2(c1 * np.exp(-h / a), workers=wk).real; lam[lam < 0] = 0
            z = rng.standard_normal((P, Q)) + 1j * rng.standard_normal((P, Q))
            f = sfft.fft2(np.sqrt(lam) * z, workers=wk).real / np.sqrt(P * Q)
            out[:, k] = f[gi, gj] + rng.standard_normal(self.n) * np.sqrt(c0)
        return out

    # ---------------------------------------------------------------- blocks, shifts, bands
    def blocks(self, block_m):
        return (np.floor(self.cx / block_m).astype(np.int64) << 20) + np.floor(self.cy / block_m).astype(np.int64)

    def shift(self, dx, dy):
        """torus shift by (dx, dy) metres inside the bounding box; returns the index of the cell containing each
        shifted centroid (-1 where the shifted point lands outside every cell)."""
        x0, x1, y0, y1 = self.bbox; w, hh = (x1 - x0) + 1e-6, (y1 - y0) + 1e-6
        sx = x0 + (self.cx - x0 + dx) % w; sy = y0 + (self.cy - y0 + dy) % hh
        return self.owner_of_points(np.c_[sx, sy])

    def band_weights(self, radius_m):
        from scipy.spatial import cKDTree
        t = cKDTree(np.c_[self.cx, self.cy]); pairs = t.query_pairs(radius_m, output_type="ndarray")
        r = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(self.n)]); c = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(self.n)])
        return sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(self.n, self.n))


class LatticeUnits:
    """the historical integer-lattice behaviour (1-km cells) behind the same interface — comparison layer only."""
    def __init__(self, gx, gy, cell_m=1000.0):
        self.gx = np.asarray(gx, np.int64); self.gy = np.asarray(gy, np.int64); self.cell_m = float(cell_m); self.n = len(gx)
        self.cx = (self.gx + 0.5) * cell_m; self.cy = (self.gy + 0.5) * cell_m

    def subset(self, idx):
        idx = np.asarray(idx); return LatticeUnits(self.gx[idx], self.gy[idx], self.cell_m)

    def contiguity(self, order=3, queen=True):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "graph_pipeline"))
        import s44_content_regions as S44
        return S44.contiguity(self.gx, self.gy, radius=order)

    def variograms(self, F, rng, **kw):
        import s44_content_regions as S44
        pars, vg = S44.fit_variograms(self.gx, self.gy, F, rng)
        return np.c_[pars[:, 0] * self.cell_m, pars[:, 1], pars[:, 2]], vg

    def grf_draw(self, pars, rng, **kw):
        import s44_content_regions as S44
        return S44.grf_draw(self.gx, self.gy, np.c_[pars[:, 0] / self.cell_m, pars[:, 1], pars[:, 2]], rng)

    def blocks(self, block_m):
        return (np.floor(self.cx / block_m).astype(np.int64) << 20) + np.floor(self.cy / block_m).astype(np.int64)


# ---------------------------------------------------------------- battery
def _synthetic_partition(seed=0):
    """a random quadtree partition on a 64 x 64 km square: squares of 16 km .. 250 m, no merging."""
    import pandas as pd
    rng = np.random.default_rng(seed); rows = []
    def rec(level, ix, iy):
        s = ROOT / 2 ** level
        if level < 11 and (rng.random() < 0.55 or level < 7):
            for a in (0, 1):
                for b in (0, 1):
                    rec(level + 1, 2 * ix + a, 2 * iy + b)
        else:
            rows.append(dict(cell_id=int(_pack(level, np.int64(ix), np.int64(iy))), level=level, size_m=s, cx=X0 + (ix + 0.5) * s, cy=Y0 + (iy + 0.5) * s,
                             members=[int(_pack(level, np.int64(ix), np.int64(iy)))]))
    rec(5, 0, 0)                         # level 5 = 16,384 m root square
    return pd.DataFrame(rows)


def battery(verbose=True):
    rep = {}; t0 = time.time()
    cells = _synthetic_partition(); U = PartitionUnits(cells)
    A = U.adjacency(queen=False); AQ = U.adjacency(queen=True)
    # (1) adjacency: symmetric, rook ⊂ queen, every interior square has >= 4 rook neighbours, and it matches a brute-force check
    sym = (A != A.T).nnz == 0 and (AQ != AQ.T).nnz == 0; sub = (A - A.multiply(AQ)).nnz == 0
    deg = np.asarray(A.sum(1)).ravel(); xmin, xmax, ymin, ymax = U.bbox
    interior = (cells.cx > xmin + 2000) & (cells.cx < xmax - 2000) & (cells.cy > ymin + 2000) & (cells.cy < ymax - 2000)
    # brute force on 300 random cells: two squares are rook-adjacent iff they share an edge segment of positive length
    def touch(i, j, corner):
        si, sj = cells.size_m[i], cells.size_m[j]; xi0, yi0 = cells.cx[i] - si / 2, cells.cy[i] - si / 2; xj0, yj0 = cells.cx[j] - sj / 2, cells.cy[j] - sj / 2
        ox = min(xi0 + si, xj0 + sj) - max(xi0, xj0); oy = min(yi0 + si, yj0 + sj) - max(yi0, yj0)
        return (abs(ox) < 1e-6 and oy > 1e-6) or (abs(oy) < 1e-6 and ox > 1e-6) or (corner and abs(ox) < 1e-6 and abs(oy) < 1e-6)
    rng = np.random.default_rng(1); test = rng.choice(U.n, 300, replace=False); mism = 0
    Ad = A.tolil(); AQd = AQ.tolil()
    for i in test:
        for j in range(U.n):
            if j == i: continue
            if (Ad[i, j] != 0) != touch(i, j, False): mism += 1
            if (AQd[i, j] != 0) != touch(i, j, True): mism += 1
    rep["adjacency"] = dict(n_cells=int(U.n), symmetric=bool(sym), rook_subset_of_queen=bool(sub), min_rook_degree_interior=int(deg[interior.to_numpy()].min()), brute_force_mismatches=int(mism),
                            pass_=bool(sym and sub and mism == 0 and deg[interior.to_numpy()].min() >= 4))
    # (2) owner lookup: centroids resolve to their own cell; random points resolve to the square containing them
    own = U.owner_of_points(np.c_[U.cx, U.cy]); pts = np.c_[rng.uniform(xmin, xmax, 5000), rng.uniform(ymin, ymax, 5000)]; o2 = U.owner_of_points(pts)
    inside = np.all(np.abs(pts - np.c_[U.cx[o2], U.cy[o2]]) <= cells.size_m.to_numpy()[o2][:, None] / 2 + 1e-6, axis=1)
    rep["owner"] = dict(centroid_self=float((own == np.arange(U.n)).mean()), random_points_inside=float(inside.mean()), pass_=bool((own == np.arange(U.n)).all() and inside.all()))
    # (3) GRF range recovery: draw with a known range, refit the variogram
    a_true = 4000.0; pars = np.array([[a_true, 0.05, 0.95]]); G = U.grf_draw(pars, np.random.default_rng(2), spacing=250.0)
    p_fit, _ = U.variograms(G, np.random.default_rng(3), max_m=40_000.0, min_m=250.0)
    rep["grf_range"] = dict(a_true_m=a_true, a_fit_m=float(p_fit[0, 0]), nugget_share_fit=float(p_fit[0, 1] / (p_fit[0, 1] + p_fit[0, 2])), pass_=bool(0.5 * a_true <= p_fit[0, 0] <= 2.0 * a_true))
    # (4) shift: a shift of (0, 0) is the identity; a shift and its inverse round-trip for most cells (unions are not convex)
    s0 = U.shift(0.0, 0.0); s1 = U.shift(3333.0, -777.0); back = U.shift(-3333.0, 777.0)[s1[s1 >= 0]]
    rep["shift"] = dict(identity=float((s0 == np.arange(U.n)).mean()), coverage=float((s1 >= 0).mean()), roundtrip=float((back == np.flatnonzero(s1 >= 0)).mean()), pass_=bool((s0 == np.arange(U.n)).all() and (s1 >= 0).mean() > 0.99))
    # (5) band weights: symmetric with unit diagonal
    Wb = U.band_weights(2500.0); rep["band"] = dict(symmetric=bool((Wb != Wb.T).nnz == 0), diag=float(Wb.diagonal().mean()), pass_=bool((Wb != Wb.T).nnz == 0 and Wb.diagonal().min() == 1))
    # (6) the registered partition itself: adjacency builds, components, degree distribution
    P = Partition.load(); UR = PartitionUnits(P.cells); AR = UR.adjacency(queen=True)
    from scipy.sparse.csgraph import connected_components
    nc, lab = connected_components(AR, directed=False); big = np.bincount(lab).max(); degR = np.asarray(AR.sum(1)).ravel()
    rep["registered_partition"] = dict(n_cells=int(UR.n), n_squares=int(len(UR.sq)), components=int(nc), largest_component_frac=float(big / UR.n), degree_median=float(np.median(degR)), isolated=int((degR == 0).sum()),
                                       pass_=bool(big / UR.n > 0.95))
    rep["verdict"] = "PASS" if all(v["pass_"] for k, v in rep.items() if isinstance(v, dict)) else "FAIL"; rep["seconds"] = round(time.time() - t0, 1)
    if verbose:
        for k, v in rep.items(): print(k, v)
    return rep


if __name__ == "__main__":
    import json
    rep = battery(); json.dump(rep, open(os.path.join(HERE, "units_battery.json"), "w"), indent=1)
    if rep["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "at": time.strftime("%FT%T")}, open(os.path.join(HERE, "UNITS_BATTERY_CERTIFIED.marker"), "w"))
    raise SystemExit(0 if rep["verdict"] == "PASS" else 1)

#!/usr/bin/env python
"""pool_grid.py — fast pooling of per-voxel features (2026-09-04): accumulate once on a fine grid, pool from cell sums.

A window has ~300k voxels × 1224-d; pooling by radius queries over voxels cost ~12 s per window in Python (27 min per
tile, ~3,000 CPU-hours nationally). Instead: bin voxels on a `cell` m grid (sum + count per cell, and per named class
group), then any disc pool is a masked sum over a few thousand cells — O(cells) per read, exact up to the cell size
(2 m against 25–100 m pooling radii). Equivalence vs the voxel-level pools is checked by `selftest()`.
"""
import numpy as np

class GridPool:
    def __init__(self, F, P, G=None, cell=2.0, groups=None):
        """F (Nv, D) float32 features; P (Nv, 3) coords relative to the window centre; G (Nv,) int group or None;
        groups: dict name -> tuple of group codes for per-group accumulators."""
        self.cell = float(cell); D = F.shape[1]
        ix = np.floor(P[:, 0] / cell).astype(np.int64); iy = np.floor(P[:, 1] / cell).astype(np.int64)
        self.x0, self.y0 = ix.min(), iy.min(); nx, ny = ix.max() - self.x0 + 1, iy.max() - self.y0 + 1
        key = (ix - self.x0) * ny + (iy - self.y0); self.nx, self.ny = nx, ny
        uniq, inv = np.unique(key, return_inverse=True); self.n = len(uniq)
        from scipy import sparse
        S = sparse.csr_matrix((np.ones(len(inv), np.float32), (inv, np.arange(len(inv)))), shape=(self.n, len(inv)))   # cells x voxels
        self.sum = np.asarray(S @ F.astype(np.float32), dtype=np.float64)
        self.cnt = np.bincount(inv, minlength=self.n).astype(np.float64)
        self.cx = ((uniq // ny) + self.x0 + 0.5) * cell; self.cy = ((uniq % ny) + self.y0 + 0.5) * cell
        self.gsum, self.gcnt = {}, {}
        if G is not None and groups:
            for name, codes in groups.items():
                m = np.isin(G, codes)
                if not m.any(): continue
                Sg = sparse.csr_matrix((np.ones(int(m.sum()), np.float32), (inv[m], np.flatnonzero(m))), shape=(self.n, len(inv)))
                self.gsum[name] = np.asarray(Sg @ F.astype(np.float32), dtype=np.float64); self.gcnt[name] = np.bincount(inv[m], minlength=self.n).astype(np.float64)
    def disc(self, ox, oy, r, group=None, min_n=5):
        """mean feature over voxels within r of (ox, oy); returns (mean f32 or None, n)."""
        m = (self.cx - ox) ** 2 + (self.cy - oy) ** 2 <= r * r
        if group is None: s, c = self.sum, self.cnt
        else:
            if group not in self.gsum: return None, 0
            s, c = self.gsum[group], self.gcnt[group]
        n = c[m].sum()
        if n < min_n: return None, int(n)
        return (s[m].sum(0) / n).astype(np.float32), int(n)
    def discs(self, ox, oy, r, group=None, min_n=5):
        """vectorised: ox, oy arrays -> (means (k, D) with NaN rows where n < min_n, n (k,))."""
        ox = np.asarray(ox, float); oy = np.asarray(oy, float)
        if group is None: s, c = self.sum, self.cnt
        else:
            if group not in self.gsum: return np.full((len(ox), self.sum.shape[1]), np.nan, np.float32), np.zeros(len(ox), int)
            s, c = self.gsum[group], self.gcnt[group]
        M = ((self.cx[None, :] - ox[:, None]) ** 2 + (self.cy[None, :] - oy[:, None]) ** 2 <= r * r).astype(np.float64)   # (k, cells)
        n = M @ c; out = (M @ s) / np.maximum(n, 1)[:, None]
        out[n < min_n] = np.nan
        return out.astype(np.float32), n.astype(int)

def selftest(n=200_000, D=64, seed=0):
    """grid pools vs exact voxel pools on a synthetic window: the difference is the 2 m boundary discretisation."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); R = 100.0
    rr = R * np.sqrt(rng.uniform(0, 1, n)); th = rng.uniform(0, 2 * np.pi, n)
    P = np.stack([rr * np.cos(th), rr * np.sin(th), rng.uniform(0, 30, n)], 1).astype(np.float32)
    F = (rng.standard_normal((n, D)) + 0.02 * P[:, :1]).astype(np.float32); G = rng.integers(0, 4, n)
    gp = GridPool(F, P, G, cell=2.0, groups={'a': (0,), 'b': (1, 2)}); tree = cKDTree(P[:, :2])
    worst = 0.0; fscale = float(F.std())
    for (ox, oy, r) in [(0, 0, 25), (0, 0, 50), (30, -20, 100), (-45, 45, 25)]:
        idx = tree.query_ball_point([ox, oy], r); exact = F[idx].mean(0); fast, cnt = gp.disc(ox, oy, r)
        worst = max(worst, float(np.abs(fast - exact).max() / fscale))
        ia = np.array(idx)[G[idx] == 0]; ex_a = F[ia].mean(0); fa, _ = gp.disc(ox, oy, r, 'a')
        worst = max(worst, float(np.abs(fa - ex_a).max() / fscale))
    fast_v, _ = gp.discs([0, 30], [0, -20], 50); ex0 = F[tree.query_ball_point([0, 0], 50)].mean(0)
    worst = max(worst, float(np.abs(fast_v[0] - ex0).max() / fscale))
    print(f'pool_grid selftest: {n} voxels, {gp.n} cells, worst deviation vs exact voxel pools = {100*worst:.2f} % of the feature scale (2 m boundary discretisation on 25-100 m discs)')
    return worst

if __name__ == '__main__':
    selftest()

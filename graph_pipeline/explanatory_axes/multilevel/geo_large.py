"""Output-rank geographic head fits for large feature counts (user 2026-10-05 15:40: geography at every length; 2026-10-06
09:03: fine-length features D1 / D2). New code beside geo_heads.py (unchanged; its sha is bound into completed fits).

The fit is fit_rank's statistics path ("repair round 3", v2/multilevel_geographic_solver_repair_20261005.md) with the same
objective, the same D step (geo_heads.RankProblem.step_D, unchanged code), the same starting directions (init_D), the same
stopping rule (relative objective gain <= 1e-9 or a stationary D step, cap STATS_CYCLES) and the same acceptance: cycle 0's
L and the final L are accepted only with a fresh streamed relative residual <= 1e-10 against geo_heads.RankProblem.operator
with the right-hand side recomputed by geo_heads.RankProblem.rhs, an objective not above the incumbent's (directly
evaluated, RankProblem.value), and geo_heads._final_verification (streamed vs statistics objective within 1e-9, not above
cycle 0 nor its start). Only the L solve at fixed D changes, from an assembled n x n Cholesky (n = m r) to:

  * the SAME reduced operator, matrix-free over the fit rows:  A(L) = sum_r g_r phi_r phi_r^T L (D^T M_r D) + lambda L,
    phi_r the centred, whitened local-window feature row. Rows with g = weight * delta = 0 contribute exactly nothing and
    are skipped; the others are grouped by lattice cell (every row of a cell has the same <= 4 windows), so each block of
    rows is a dense (rows x sum k_b) kernel block, evaluated with geo_local's expression (explicit coordinate differences,
    Matern-3/2, times v_b) and used for both products. Whitening and centring are LocalHead.to_beta / from_rows and the
    implicit centring vector, exactly as the streamed operator applies them;
  * preconditioned conjugate gradients to INNER_TOL (1e-12) on that operator, with the Kronecker preconditioner
    X -> G_0 X N~ + lambda X, N~ = N_0 + sum_c (tr G_c / tr G_0) KD_c (the CG-route probe, 2026-10-05: condition 1.02-1.18,
    3-7 iterations on the real reduced systems), applied through one eigendecomposition of G_0 (reused for every D, cycle
    and ridge) and the r x r eigendecomposition of N~;
  * statistics independent of D and of the ridge, accumulated once over the actual rows (whitened per row block):
    C = sum g phi h^T (the rhs C_b D_b and the D-step H_s = C^T L), sum g d1, sum g, G_0 = sum g phi phi^T (the
    preconditioner only) and the traces of G_c; the D-step statistics GG = sum g g_r g_r^T and GGc_c = sum g c_rc g_r g_r^T
    are taken in the pass that computes A(L) at the accepted L (RankProblem.d_stats_reduced's sums, regrouped).
A cycle's L is accepted on its true residual on the exact operator (<= 1e-10; the dense-system residual of _stats_L) and a
statistics objective sum g d1 - 2 rhs^T x + x^T A x not above the incumbent's. Only one head (one length) per fit.

Scope (2026-10-06): G_0 is held dense (m^2 float64); that bounds this route to m of a few 10^4 (8,192 m: m = 27,712,
6.1 GB). Finer lengths need a preconditioner without a dense G_0 (block-sparse over window pairs; see plan()).
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import geo as G
from . import geo_heads as H
from . import geo_local as GL
from . import geo_local_full as GLF
from .geo_csr_compact import CompactCSROperator, MODULE_SHA as CSR_CODE

F64 = torch.float64
CELLS = H.CELLS
MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
VERSION = 'large-matrix-free-1'
ROW_KERNEL = None                  # geo_rowkernel_fused.identity() when the runner installed it (provenance in route_identity)
INNER_TOL = 1e-12                  # PCG target on the exact reduced operator (margin below H.L_TOL = 1e-10)
PCG_MAXITER = 1000                 # iterations of one L solve (the probe needed 3-7; a bound, not a resource limit)
PCG_RESTARTS = 3                   # restarts from the iterate when the fresh residual of the operator misses INNER_TOL
BLOCK_ELEMS = 1 << 25              # float64 elements of one kernel block (256 MB)
STATS_CHECKPOINT_S = 300.0         # partial statistics are written at least this often
PRECISION_DEFAULT = 'float64'      # L solves on the float64 operator (registered); 'mixed' = float32 correction solves with
                                   # float64 residuals/refinement and the float64 fallback (Codex instruction 2, 2026-10-06; off by default)
MIXED_SCHEDULE = (1e-2, 1e-5, 1e-5)  # relative tolerance of each successive float32 correction solve (1e-2 first)
MIXED_INNER_MAX = 20               # float32 PCG iterations per correction at most
MIXED_CORRECTIONS = 3              # corrections at most before the float64 solve from the original incumbent
GRAM_KEEP = os.environ.get('GEO_LARGE_KEEP_GRAMS', '1') == '1'   # Schwarz: keep the unshifted local matrices across ridges
                                   # in host RAM when the cgroup's remaining memory allows (else rebuild per ridge, as before)
SQRT3 = G.SQRT3


def _log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] geo_large: {msg}', flush=True)


def _dot(a, b):
    return float((a * b).sum())


# ============================================================================================================ rows
def _kernel_fn(c, Z, v, length):
    dx = c[:, 0:1] - Z[None, :, 0]
    dy = c[:, 1:2] - Z[None, :, 1]
    z = SQRT3 * torch.sqrt(dx * dx + dy * dy) / length
    return (1.0 + z) * torch.exp(-z) * v[:, None]


_COMPILED = dict(fn=None, on=os.environ.get('GEO_LARGE_COMPILE', '1') == '1')


def kernel_block(c, Z, v, length):
    """v_b(s) k_l(s, Z_b) for rows c (n, 2) and landmarks Z (k, 2): geo_local's row expression (explicit differences, no Gram
    expansion; z = sqrt(3) r / l; (1 + z) exp(-z); times v). Revision 4: on CUDA the same float64 expression as one fused
    torch.compile kernel (one write per entry instead of ~10 elementwise passes; H200 parity with the eager expression
    3.3e-16 absolute, CODEX_FUSION_PARITY.json); GEO_LARGE_COMPILE=0, a CPU tensor or a compile failure use the eager
    expression in place on two n x k buffers (revision 1)."""
    if c.is_cuda and _COMPILED['on']:
        try:
            if _COMPILED['fn'] is None:
                _COMPILED['fn'] = torch.compile(_kernel_fn, dynamic=True)
            return _COMPILED['fn'](c, Z, v, float(length))
        except Exception as error:
            _COMPILED['on'] = False
            _log(f'torch.compile unavailable ({type(error).__name__}: {str(error)[:200]}); eager kernel blocks')
    K = c[:, 0:1] - Z[None, :, 0]
    K.mul_(K)
    T = c[:, 1:2] - Z[None, :, 1]
    T.mul_(T)
    K.add_(T)
    K.sqrt_()
    K.mul_(SQRT3).div_(float(length))
    torch.neg(K, out=T)
    T.exp_()
    K.add_(1.0).mul_(T)
    K.mul_(v[:, None])
    return K


def _kernel_fn32(c, Z, v, length):
    dx = c[:, 0:1] - Z[None, :, 0]
    dy = c[:, 1:2] - Z[None, :, 1]
    z = SQRT3 * torch.sqrt(dx * dx + dy * dy) / length
    return (1.0 + z) * torch.exp(-z) * v[:, None]


_COMPILED32 = dict(fn=None, on=os.environ.get('GEO_LARGE_COMPILE', '1') == '1')


def kernel_block32(c, Z, v, length):
    """kernel_block in float32 WORK BUFFERS (mixed-precision correction solves only): the block's coordinates and landmarks
    are first shifted to the block's own origin (its first row) in float64, then cast, so no absolute EPSG:2056 coordinate
    (~2.6e6 m) is ever rounded to float32; window weights v are cast after the shift. Same expression as kernel_block."""
    o = c[:1]
    c32, Z32, v32 = (c - o).float(), (Z - o).float(), v.float()
    if c.is_cuda and _COMPILED32['on']:
        try:
            if _COMPILED32['fn'] is None:
                _COMPILED32['fn'] = torch.compile(_kernel_fn32, dynamic=True)
            return _COMPILED32['fn'](c32, Z32, v32, float(length))
        except Exception as error:
            _COMPILED32['on'] = False
            _log(f'torch.compile unavailable for float32 ({type(error).__name__}: {str(error)[:200]}); eager float32 blocks')
    return _kernel_fn32(c32, Z32, v32, float(length))


def cache_cells(cache, idx):
    """Cell distributions (len(idx), 64) float64 of cache rows idx (capture level: stored; view level: from the bits)."""
    if cache.level == 'view':
        return H.cells_of_bits(np.ascontiguousarray(cache.a['bits'][idx]), 'cpu')
    return torch.as_tensor(np.ascontiguousarray(cache.a['cells'][idx]), dtype=F64)


class Block:
    __slots__ = ('rows', 'c', 'g', 'v', 'cells', 'wins', 'n')


class RowLayout:
    """Rows `rows` of a cache (default: every row with g = weight * delta != 0) sorted by lattice cell of the head; per cell
    its existing windows (corner slot, window, feature range). Per-row arrays live on `device` when `resident`, else on the
    host and move per block. blocks() yields row blocks of at most block_elems kernel entries."""

    def __init__(self, cache, head, rows=None, device='cpu', resident=True, block_elems=BLOCK_ELEMS):
        a = cache.a
        self.head, self.dev, self.block_elems = head, torch.device(device), int(block_elems)
        if rows is None:
            g_all = np.asarray(a['weight'], np.float64) * np.asarray(a['delta']).astype(np.float64)
            rows = np.flatnonzero(g_all != 0)
        rows = np.asarray(rows, np.int64)
        coords = np.asarray(a['coords'][rows], np.float64)
        if not np.isfinite(coords).all():
            raise ValueError('a row with nonzero geographic weight has no finite coordinate')
        ct = torch.as_tensor(coords)
        b, h, v = GL.window_weights(ct, head.L, head.origin)
        key = GL.encode_keys(b)
        hk = head.keys.cpu()
        W = int(hk.shape[0])
        wi = torch.searchsorted(hk, key.reshape(-1)).reshape(key.shape).clamp(max=max(W - 1, 0))
        ex = hk[wi] == key
        v = torch.where(ex & (h > 0), v, torch.zeros_like(v))
        wid = torch.where(ex, wi, torch.full_like(wi, -1))
        cell = key[:, 0]
        order = torch.argsort(cell, stable=True)
        cell, wid = cell[order], wid[order]
        self.rows = rows[order.numpy()]
        self.n = int(len(self.rows))
        tgt = self.dev if resident else torch.device('cpu')
        pin = (not resident) and self.dev.type == 'cuda'
        put = lambda x: (x.pin_memory() if pin else x.to(tgt))
        self.c = put(ct[order].contiguous())
        self.v = put(v[order].contiguous())
        g = np.asarray(a['weight'][self.rows], np.float64) * np.asarray(a['delta'][self.rows]).astype(np.float64)
        self.g = put(torch.as_tensor(g))
        self.cells = put(cache_cells(cache, self.rows).contiguous())
        _, cnt = torch.unique_consecutive(cell, return_counts=True)
        ends = np.cumsum(cnt.numpy())
        starts = ends - cnt.numpy()
        off = head.off.cpu().numpy()
        wid_np = wid.numpy()
        self.groups = []
        for s, e in zip(starts, ends):
            ws = [(j, int(wid_np[s, j]), int(off[wid_np[s, j]]), int(off[wid_np[s, j] + 1]))
                  for j in range(4) if wid_np[s, j] >= 0]
            self.groups.append((int(s), int(e), ws))
        self.nnz = int(sum((e - s) * sum(hi - lo for _, _, lo, hi in ws) for s, e, ws in self.groups))

    def blocks(self, check=None, groups=None):
        for gi in (range(len(self.groups)) if groups is None else groups):
            s, e, ws = self.groups[gi]
            width = max(1, sum(hi - lo for _, _, lo, hi in ws))
            step = max(1, self.block_elems // width)
            for a in range(s, e, step):
                if check is not None:
                    check()
                b = Block()
                sl = slice(a, min(e, a + step))
                b.rows, b.n, b.wins = sl, sl.stop - sl.start, ws
                b.c = self.c[sl].to(self.dev, non_blocking=True)
                b.g = self.g[sl].to(self.dev, non_blocking=True)
                b.v = self.v[sl].to(self.dev, non_blocking=True)
                b.cells = self.cells[sl].to(self.dev, non_blocking=True)
                yield gi, b

    def kernels(self, b):
        hd = self.head
        return [kernel_block(b.c, hd.Z[lo:hi], b.v[:, j], hd.length) for j, _, lo, hi in b.wins]


class Operator:
    """The exact reduced operator A(L) at the D of a geo_heads.RankProblem, matrix-free over a RowLayout."""

    def __init__(self, layout, head, Q):
        self.lay, self.head, self.Q = layout, head, int(Q)
        self.passes = 0
        self.seconds = 0.0

    mode = 'dense'

    def apply(self, L, rp, lam, stats=False, check=None, keep_f=False):
        """(A(L), D-step sums at L when `stats`: GG = sum g f f^T, GGc_c = sum g c_c f f^T with f_r = L^T phi_r; with
        keep_f also F = f_r of every layout row)."""
        t0 = time.time()
        hd = self.head
        beta = hd.to_beta(L)
        cb = hd.center_raw @ beta
        R = L.shape[1]
        acc = torch.zeros_like(beta)
        colsum = torch.zeros(R, dtype=F64, device=beta.device)
        GG = torch.zeros(R, R, dtype=F64, device=beta.device) if stats else None
        GGc = torch.zeros(CELLS, R, R, dtype=F64, device=beta.device) if (stats and self.Q) else None
        Fr = torch.empty(self.lay.n, R, dtype=F64, device=beta.device) if keep_f else None
        for _, b in self.lay.blocks(check):
            Ks = self.lay.kernels(b)
            f = (-cb).expand(b.n, R).clone()
            for K, (_, _, lo, hi) in zip(Ks, b.wins):
                f.addmm_(K, beta[lo:hi])
            y = b.g[:, None] * rp._Ng(b.cells, f)
            for K, (_, _, lo, hi) in zip(Ks, b.wins):
                acc[lo:hi].addmm_(K.T, y)
            colsum += y.sum(0)
            if stats:
                wg = b.g[:, None] * f
                GG += f.T @ wg
                if GGc is not None:
                    GGc += torch.einsum('vc,vr,vs->crs', b.cells, wg, f)
            if Fr is not None:
                Fr[b.rows] = f
        acc -= hd.center_raw[:, None] * colsum[None, :]
        out = float(lam) * L + hd.from_rows(acc)
        self.passes += 1
        self.seconds += time.time() - t0
        return out, (dict(GG=GG, GGc=GGc, F=Fr) if stats else None)

    def apply32(self, L, rp, lam, check=None):
        """A(L) with float32 work buffers (mixed-precision correction solves): float32 kernel blocks (kernel_block32) and
        block GEMMs; the footprint algebra (rp._Ng on N0/KD), the per-feature accumulation, centring, ridge and from_rows
        stay float64. No D-step sums (those come from the float64 pass at the accepted solution). Not counted in `passes`."""
        t0 = time.time()
        hd = self.head
        beta = hd.to_beta(L)
        cb = hd.center_raw @ beta
        R = L.shape[1]
        beta32, cb32 = beta.float(), cb.float()
        acc = torch.zeros_like(beta)
        colsum = torch.zeros(R, dtype=F64, device=beta.device)
        for _, b in self.lay.blocks(check):
            Ks = [kernel_block32(b.c, hd.Z[lo:hi], b.v[:, j], hd.length) for j, _, lo, hi in b.wins]
            f = (-cb32).expand(b.n, R).clone()
            for K, (_, _, lo, hi) in zip(Ks, b.wins):
                f.addmm_(K, beta32[lo:hi])
            y = b.g[:, None] * rp._Ng(b.cells, f.double())
            y32 = y.float()
            for K, (_, _, lo, hi) in zip(Ks, b.wins):
                acc[lo:hi] += (K.T @ y32).double()
            colsum += y.sum(0)
        acc -= hd.center_raw[:, None] * colsum[None, :]
        out = float(lam) * L + hd.from_rows(acc)
        self.passes32 = getattr(self, 'passes32', 0) + 1
        self.seconds32 = getattr(self, 'seconds32', 0.0) + (time.time() - t0)
        return out

    def rhs_pass(self, Y, check=None):
        """sum_r g_r phi_r Y_r^T for per-layout-row values Y (n x R): RankProblem.rhs's sum with Y_r = D^T h_r."""
        hd = self.head
        acc = torch.zeros(hd.m, Y.shape[1], dtype=F64, device=hd.device)
        colsum = torch.zeros(Y.shape[1], dtype=F64, device=hd.device)
        for _, b in self.lay.blocks(check):
            y = b.g[:, None] * Y[b.rows]
            for K, (_, _, lo, hi) in zip(self.lay.kernels(b), b.wins):
                acc[lo:hi].addmm_(K.T, y)
            colsum += y.sum(0)
        acc -= hd.center_raw[:, None] * colsum[None, :]
        return hd.from_rows(acc)


class CSROperator:
    """The same operator with the rows in compressed-row form (geo_local.LocalHead.rows, the streamed operator's own row
    arithmetic and centring) over the layout's rows in blocks of `rows`: for lengths with many small cells, where per-cell
    dense blocks would be bound by kernel launches."""
    mode = 'csr'

    def __init__(self, layout, head, Q, block_elems=BLOCK_ELEMS):
        self.lay, self.head, self.Q = layout, head, int(Q)
        nnz_row = max(1.0, layout.nnz / max(layout.n, 1))
        self.rows = int(max(256, min(1 << 17, block_elems // (12 * nnz_row))))
        self.passes, self.seconds = 0, 0.0

    def _blocks(self, check):
        lay, dev = self.lay, self.head.device
        for a in range(0, lay.n, self.rows):
            if check is not None:
                check()
            sl = slice(a, min(lay.n, a + self.rows))
            c = lay.c[sl].to(dev)
            yield sl, self.head.rows(c), lay.g[sl].to(dev), lay.cells[sl].to(dev)

    def apply(self, L, rp, lam, stats=False, check=None, keep_f=False):
        t0 = time.time()
        hd = self.head
        beta = hd.to_beta(L)
        R = L.shape[1]
        acc = torch.zeros_like(beta)
        GG = torch.zeros(R, R, dtype=F64, device=beta.device) if stats else None
        GGc = torch.zeros(CELLS, R, R, dtype=F64, device=beta.device) if (stats and self.Q) else None
        Fr = torch.empty(self.lay.n, R, dtype=F64, device=beta.device) if keep_f else None
        for sl, r, g, cells in self._blocks(check):
            f = r.mm(beta)
            y = g[:, None] * rp._Ng(cells, f)
            acc += r.tmm(y)
            if stats:
                wg = g[:, None] * f
                GG += f.T @ wg
                if GGc is not None:
                    GGc += torch.einsum('vc,vr,vs->crs', cells, wg, f)
            if Fr is not None:
                Fr[sl] = f
        out = float(lam) * L + hd.from_rows(acc)
        self.passes += 1
        self.seconds += time.time() - t0
        return out, (dict(GG=GG, GGc=GGc, F=Fr) if stats else None)

    def rhs_pass(self, Y, check=None):
        hd = self.head
        acc = torch.zeros(hd.m, Y.shape[1], dtype=F64, device=hd.device)
        for sl, r, g, _ in self._blocks(check):
            acc += r.tmm(g[:, None] * Y[sl])
        return hd.from_rows(acc)


class HStream:
    """Passes over h in the cache's natural order for the C-free mode (C = sum g phi h^T too large to hold): D^T h_r of
    every layout row at a D (the rhs then takes one row pass, Operator.rhs_pass), and H_s = sum_r g_r h_r f_r^T from the
    f_r of the last fresh pass (the D-step statistic C^T L)."""

    def __init__(self, cache, layout, device, rows=1 << 15):
        self.cache, self.lay, self.dev, self.rows = cache, layout, torch.device(device), int(rows)
        inv = np.full(cache.N, -1, np.int64)
        inv[layout.rows] = np.arange(layout.n)
        self.inv = inv

    def _chunks(self):
        a_ = self.cache.a
        for a in range(0, self.cache.N, self.rows):
            e = min(self.cache.N, a + self.rows)
            pos = self.inv[a:e]
            ok = np.flatnonzero(pos >= 0)
            if len(ok):
                h = torch.as_tensor(np.asarray(a_['h'][a:e])[ok]).to(self.dev, F64)
                yield torch.as_tensor(pos[ok], device=self.dev), h

    def hD(self, Dc):
        out = torch.zeros(self.lay.n, Dc.shape[1], dtype=F64, device=self.dev)
        for pos, h in self._chunks():
            out[pos] = h @ Dc.to(self.dev)
        return out

    def Hs(self, Fr, g):
        out = None
        for pos, h in self._chunks():
            p = h.T @ (g[pos][:, None] * Fr[pos])
            out = p if out is None else out + p
        return out


# ============================================================================================================ statistics
def stats_identity(cache, head):
    return dict(kind='large-L-statistics', version=VERSION, code=MODULE_SHA, solver_code=H._CODE_SHA,
                row_code=dict(H.ROW_CODE), cache=H.cache_identity(cache), features=[H.feature_identity(head)],
                K=int(cache.K), dtype='float64', whitening='per row block')


def _whiten(head, K, w):
    """R_w^-1 K^T (k x n): whitened rows of window w as columns."""
    k = K.shape[1]
    wid, R = head.buckets[k]
    return torch.linalg.solve_triangular(R[int(head.slot[w])], K.T, upper=False)


def statistics(cache, head, layout, Q, path=None, g0_device=None, nat_rows=1 << 14, check=None, log=_log,
               every_s=STATS_CHECKPOINT_S, dense_g0=True, g0_sweep=True, store_C=True):
    """C = sum g phi h^T (m x K), G_0 = sum g phi phi^T (m x m, dense), tr G_0, tr G_c (64), sum g d1, sum g, over every row
    (phi centred and whitened per row block; rows with g = 0 add exactly nothing). G_0 on g0_device (default the head's).
    With `path`, complete statistics of the same identity are reused, partial sums resume (G_0 by cell group, C by
    natural row chunk) and are written every `every_s` seconds. Returns dict(C, G0, tr0, trc, sd1, sw, meta)."""
    from .store import digest
    dev = head.device
    gdev = torch.device(g0_device or dev)
    g0_sweep = bool(g0_sweep or dense_g0)
    ident = dict(stats_identity(cache, head), dense_g0=bool(dense_g0), g0_sweep=g0_sweep, store_C=bool(store_C))
    key = digest(ident)
    d = None if path is None else Path(path) / key[:24]
    if d is not None and (d / 'stats.pt').exists():
        z = torch.load(d / 'stats.pt', map_location='cpu', weights_only=True)
        if z.get('key') == key:
            log(f'statistics {key[:12]} reused')
            return dict(C=None if z.get('C') is None else z['C'].to(dev), G0=z.get('G0'), tr0=float(z['tr0']), trc=z['trc'].to(dev), sd1=float(z['sd1']),
                        sw=float(z['sw']), meta=dict(z['meta'], reused=True))
    m, K, N = head.m, cache.K, cache.N
    st = dict(G0=torch.zeros(m, m, dtype=F64, device=gdev) if dense_g0 else torch.zeros(0, dtype=F64, device=gdev), p=torch.zeros(m, dtype=F64, device=dev),
              W=torch.zeros((), dtype=F64, device=dev), tr0=torch.zeros((), dtype=F64, device=dev),
              trc=torch.zeros(CELLS, dtype=F64, device=dev),
              C=torch.zeros(m, K, dtype=F64, device=dev) if store_C else torch.zeros(0, dtype=F64, device=dev),
              hs=torch.zeros(K, dtype=F64, device=dev), sd1=torch.zeros((), dtype=F64, device=dev),
              sw=torch.zeros((), dtype=F64, device=dev))
    prog = dict(group=0, row=0)
    if d is not None and (d / 'partial.pt').exists():
        z = torch.load(d / 'partial.pt', map_location='cpu', weights_only=True)
        if z.get('key') == key:
            st = {k: z[k].to(gdev if k == 'G0' else dev) for k in st}
            prog = dict(group=int(z['group']), row=int(z['row']))
            log(f'statistics {key[:12]} resume at group {prog["group"]}, row {prog["row"]}')
    t0 = last = time.time()

    def save():
        from .geo_heads import _save
        from . import model as M
        _save(M._plain(dict({k: v.cpu() for k, v in st.items()}, key=key, identity=ident, **prog)), d / 'partial.pt')

    ct = head.from_rows(head.center_raw[:, None])[:, 0]          # whitened centring vector R^-1 c
    ct2 = float((ct * ct).sum())
    if not g0_sweep and prog['group'] == 0:                # no G_0: the cell weights of N~ are the mass-weighted cells
        gl = layout.g.to(dev)
        st['tr0'] += gl.sum()
        st['trc'] += layout.cells.to(dev).T @ gl
        prog['group'] = len(layout.groups)
    # ---- G_0 and the traces: cell groups in layout order, one local Gram per group (sum k)^2 on the head's device
    for gi in range(prog['group'], len(layout.groups)):
        s, e, ws = layout.groups[gi]
        if not ws:
            prog['group'] = gi + 1
            continue
        loc = {(i, j): torch.zeros(ws[i][3] - ws[i][2], ws[j][3] - ws[j][2], dtype=F64, device=dev)
               for i in range(len(ws)) for j in range(i, len(ws))} if dense_g0 else {}
        for _, b in layout.blocks(check, groups=[gi]):
            PT = [_whiten(head, K, w) for K, (_, w, _, _) in zip(layout.kernels(b), b.wins)]
            gP = [P * b.g[None, :] for P in PT]
            for i in range(len(ws)):
                for j in range(i, len(ws) if dense_g0 else i):
                    loc[i, j].addmm_(PT[i], gP[j].T, alpha=0.5 if i == j else 1.0)
                lo, hi = ws[i][2], ws[i][3]
                st['p'][lo:hi] += PT[i] @ b.g
            nrm2 = sum((P * P).sum(0) for P in PT)
            dotc = sum(ct[lo:hi] @ P for P, (_, _, lo, hi) in zip(PT, ws))
            phi2 = nrm2 - 2.0 * dotc + ct2
            st['tr0'] += (b.g * phi2).sum()
            st['trc'] += b.cells.T @ (b.g * phi2)
            st['W'] += b.g.sum()
        for (i, j), X in loc.items():
            st['G0'][ws[i][2]:ws[i][3], ws[j][2]:ws[j][3]] += X.to(gdev)
        del loc
        prog['group'] = gi + 1
        if d is not None and time.time() - last >= every_s:
            save()
            last = time.time()
            log(f'statistics: G_0 group {gi + 1} of {len(layout.groups)} ({time.time() - t0:.0f} s)')
    log(f'statistics: G_0 and traces done ({time.time() - t0:.0f} s)')
    # ---- C, sum g h, sum g d1, sum g: natural row chunks (sequential reads of h), rows sorted by cell inside a chunk
    a_all = cache.a
    for a in range(prog['row'], N, int(nat_rows)):
        e = min(N, a + int(nat_rows))
        g = np.asarray(a_all['weight'][a:e], np.float64) * np.asarray(a_all['delta'][a:e]).astype(np.float64)
        d1 = np.asarray(a_all['d1'][a:e], np.float64)
        st['sd1'] += torch.as_tensor(g * d1, device=dev).sum()
        st['sw'] += torch.as_tensor(g, device=dev).sum()
        sel = np.flatnonzero(g != 0)
        if len(sel) and store_C:
            hblk = torch.as_tensor(np.asarray(a_all['h'][a:e])).to(dev, F64)
            sub = RowLayout(cache, head, rows=a + sel, device=dev, block_elems=layout.block_elems)
            loc_rows = torch.as_tensor(sub.rows - a, device=dev)
            for _, b in sub.blocks(check):
                gh = b.g[:, None] * hblk[loc_rows[b.rows]]
                for K, (_, w, lo, hi) in zip(sub.kernels(b), b.wins):
                    st['C'][lo:hi].addmm_(_whiten(head, K, w), gh)
                st['hs'] += gh.sum(0)
        prog['row'] = e
        if d is not None and time.time() - last >= every_s:
            save()
            last = time.time()
            log(f'statistics: C rows {e} of {N} ({time.time() - t0:.0f} s)')
    G0 = st['G0'] if dense_g0 else None
    if dense_g0:
        G0 += G0.T.clone()
        ctg, pg = ct.to(gdev), st['p'].to(gdev)
        G0 -= torch.outer(ctg, pg) + torch.outer(pg, ctg)
        G0 += float(st['W']) * torch.outer(ctg, ctg)
    C = st['C'] - torch.outer(ct, st['hs']) if store_C else None
    out = dict(C=C, G0=G0, tr0=float(st['tr0']), trc=st['trc'], sd1=float(st['sd1']), sw=float(st['sw']))
    out['meta'] = dict(key=key, seconds=time.time() - t0, rows=int(layout.n), kernel_entries=int(layout.nnz),
                       features=int(m), groups=len(layout.groups), reused=False, device=str(dev), g0_device=str(gdev))
    if d is not None:
        from .geo_heads import _save
        from . import model as M
        from .store import atomic_json
        _save(M._plain(dict({k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items()
                             if k != 'meta' and v is not None},
                            meta=out['meta'], key=key, identity=ident)), d / 'stats.pt')
        atomic_json(d / 'manifest.json', dict(identity=ident, key=key, meta=out['meta']))
        if (d / 'partial.pt').exists():
            (d / 'partial.pt').unlink()
    return out


# ============================================================================================================ preconditioner
class Kronecker:
    """X -> (G_0 (x) N~ + lambda I)^-1 X with N~ = N_0 + sum_c (tr G_c / tr G_0) KD_c (the CG-route probe's preconditioner),
    by G_0 = Q diag(g) Q^T (computed once; eigenvalues clipped at 0, so the preconditioner is positive definite for
    lambda > 0) and N~ = V diag(mu) V^T at each D. Q lives on `device` (default G_0's)."""
    kind = 'kronecker-eigh'

    def __init__(self, stats, device=None, path=None, log=_log):
        G0 = stats['G0']
        dev = torch.device(device or G0.device)
        key = stats['meta']['key']
        f = None if path is None else Path(path) / key[:24] / 'eigh.pt'
        t = time.time()
        if f is not None and f.exists():
            z = torch.load(f, map_location='cpu', weights_only=True)
            ok = z.get('key') == key
        else:
            ok = False
        if ok:
            self.ev, self.Q = z['ev'].to(dev), z['Q'].to(dev)
        else:
            ev, Q = torch.linalg.eigh(G0.to(dev))
            self.ev, self.Q = ev, Q
            if f is not None:
                from .geo_heads import _save
                _save(dict(key=key, ev=ev.cpu(), Q=Q.cpu()), f)
        self.seconds = time.time() - t
        self.negative = int((self.ev < 0).sum())
        self.ev_min, self.ev_max = float(self.ev.min()), float(self.ev.max())
        self.ev = self.ev.clamp(min=0.0)
        self.w = (stats['trc'] / stats['tr0']).to(dev)
        self.dev = dev
        log(f'Kronecker preconditioner: eigendecomposition of G_0 ({G0.shape[0]}) {"read" if ok else "computed"} in '
            f'{self.seconds:.1f} s; eigenvalues {self.ev_min:.3e} .. {self.ev_max:.3e} ({self.negative} below 0 clipped)')

    def set(self, rp, lam):
        mu, V = n_tilde(rp, self.w, self.dev)
        self.V, self.den = V, self.ev[:, None] * mu.clamp(min=0.0)[None, :] + float(lam)

    def __call__(self, Y):
        dv = Y.device
        Z = self.Q.T @ (Y.to(self.dev) @ self.V)
        Z /= self.den
        return ((self.Q @ Z) @ self.V.T).to(dv)


def n_tilde(rp, w, dev):
    """N~ = N_0 + sum_c w_c KD_c (w_c = tr G_c / tr G_0) and its eigendecomposition."""
    Nt = rp.N0.to(dev)
    if rp.KD is not None:
        Nt = Nt + torch.einsum('c,crs->rs', w.to(dev), rp.KD.to(dev))
    mu, V = torch.linalg.eigh(0.5 * (Nt + Nt.T))
    return mu, V


def cholesky_inplace(A, block=4096, rows=16384):
    """Lower Cholesky factor of the symmetric positive definite A, overwriting A's lower triangle (right-looking blocked;
    temporaries of block^2 and rows x block only; the strict upper triangle keeps stale values and is never read)."""
    n = A.shape[0]
    for j in range(0, n, block):
        e = min(n, j + block)
        Lj, info = torch.linalg.cholesky_ex(A[j:e, j:e])
        if int(info) != 0:
            raise torch.linalg.LinAlgError(f'in-place Cholesky: leading minor {j + int(info)} not positive definite')
        A[j:e, j:e].copy_(Lj)
        for a in range(e, n, rows):
            b = min(n, a + rows)
            X = A[a:b, j:e]
            X.copy_(torch.linalg.solve_triangular(Lj, X.T, upper=False).T)
        for a in range(e, n, rows):
            b = min(n, a + rows)
            A[a:b, e:b].addmm_(A[a:b, j:e], A[e:b, j:e].T, alpha=-1.0)
        del Lj
    return A


def _shift(mu, lam):
    """The single shift lambda / mu_g of a fit (mu_g the geometric mean of N~'s eigenvalues clipped at 1e-12 mu_max) and the
    clipped eigenvalues."""
    mc = mu.clamp(min=float(mu.max()) * 1e-12)
    return float(lam) / float(torch.exp(torch.log(mc).mean())), mc


class ShiftedCholesky:
    """X -> (G_0 + s I)^-1 X N~^-1: the Kronecker preconditioner with one shift s = lambda / mu_g per fit (mu_g the geometric
    mean of N~'s eigenvalues at the fit's first D; N~^-1 exact at every D), for G_0 that fits the device but not its
    eigendecomposition (4,096 m). G_0 + s I is factored in place on the device (cholesky_inplace); a host copy of G_0
    restores it for the next ridge. Exact (= Kronecker) when N~'s eigenvalues are equal; otherwise its preconditioned
    condition is at most their spread mu_max / mu_min."""
    kind = 'cholesky-shift'

    def __init__(self, stats, device, log=_log):
        self.dev = torch.device(device)
        self.host = stats['G0'].to('cpu')
        self.A = None
        self.w = (stats['trc'] / stats['tr0']).to(self.dev)
        self.lam, self.s, self.log = None, None, log

    def set(self, rp, lam):
        mu, V = n_tilde(rp, self.w, self.dev)
        if self.lam != float(lam):
            s, _ = _shift(mu, lam)
            t = time.time()
            if self.A is None:
                self.A = self.host.to(self.dev, copy=True)                 # never the host copy itself (CPU runs)
            else:
                self.A.copy_(self.host)
            self.A.diagonal().add_(s)
            cholesky_inplace(self.A)
            self.lam, self.s = float(lam), s
            self.log(f'shifted Cholesky of G_0 ({self.A.shape[0]}) in place, shift {s:.3e} (lambda {lam:g}, N~ eigenvalues '
                     f'{float(mu.min()):.3e} .. {float(mu.max()):.3e}) in {time.time() - t:.1f} s')
        _, mc = _shift(mu, lam)
        self.Ninv = (V / mc[None, :]) @ V.T

    def __call__(self, Y):
        dv = Y.device
        # two triangular solves on the factor's lower triangle (torch.cholesky_solve copies the whole factor)
        Z = torch.linalg.solve_triangular(self.A, Y.to(self.dev) @ self.Ninv, upper=False)
        return torch.linalg.solve_triangular(self.A.T, Z, upper=True).to(dv)


def whitened_pairs(head, c, want=None, block=BLOCK_ELEMS):
    """Whitened, uncentred feature rows of coordinates c by (row, window) pair: P_rb = v_b(s_r) R_b^-1 k_l(Z_b, s_r) (the
    window block of R^-1 kappa_r), for the existing active pairs whose window is in `want` (bool per window; all if None).
    Windows of at most geo_local.GATHER_K landmarks in gathered batches, larger ones window by window. Returns
    (row, window, entry offsets, values) with the k_b entries of pair p at values[off[p]:off[p] + k_b]."""
    row, win, v, _, _, _ = GLF.pairs(head.keys, head.L, head.origin, c)
    if want is not None:
        keep = want[win]
        row, win, v = row[keep], win[keep], v[keep]
    kb = head.ksize[win]
    off = torch.cumsum(kb, 0) - kb
    vals = torch.empty(int(kb.sum()), dtype=F64, device=c.device)
    for k in torch.unique(kb).tolist():
        sel = (kb == k).nonzero().flatten()
        _, R = head.buckets[k]
        ar = torch.arange(k, device=c.device)
        if k <= GL.GATHER_K:
            step = max(1, GL.CHUNK // (k * k))
            for a in range(0, len(sel), step):
                s_ = sel[a:a + step]
                Zp = head.Z[head.off[win[s_]][:, None] + ar]
                kern = G.matern32(torch.sqrt(((c[row[s_]][:, None, :] - Zp) ** 2).sum(-1)), head.length)
                y = torch.linalg.solve_triangular(R[head.slot[win[s_]]], kern[..., None], upper=False)[..., 0]
                vals[off[s_][:, None] + ar] = y * v[s_][:, None]
        else:
            for w_ in torch.unique(win[sel]).tolist():
                s_all = sel[win[sel] == w_]
                Zb = head.Z[int(head.off[w_]):int(head.off[w_]) + k]
                Rw = R[int(head.slot[w_])]
                step = max(1, block // k)
                for a in range(0, len(s_all), step):
                    s_ = s_all[a:a + step]
                    kern = G.matern32(G.dist(c[row[s_]], Zb), head.length)
                    y = torch.linalg.solve_triangular(Rw, kern.T, upper=False).T
                    vals[off[s_][:, None] + ar] = y * v[s_][:, None]
    return row, win, off, kb, vals


def _cell_keys(xy, B, o):
    return GL.encode_keys(np.floor((xy - o) / B).astype(np.int64))


def _supercell(head, b):
    return float(head.L) * int(b)


def subdomains(head, margin, b):
    """Schwarz subdomains: super-cells of b x b lattice cells holding landmarks; subdomain c = every feature whose landmark
    lies in the super-cell extended by margin L on each side (margin <= L <= b L, so the 3 x 3 neighbourhood holds them).
    Returns (list of sorted feature arrays, list of super-cell index pairs)."""
    B, o = _supercell(head, b), np.asarray(head.origin, np.float64)
    L = float(head.L)
    Z = head.Z.cpu().numpy()
    ck = _cell_keys(Z, B, o)
    order = np.argsort(ck, kind='stable')
    uk, st_, cnt = np.unique(ck[order], return_index=True, return_counts=True)
    fcell = {int(k): order[a:a + n] for k, a, n in zip(uk, st_, cnt)}
    out, cells = [], []
    for k in uk:
        cx, cy = GL.decode_keys(np.asarray([k]))[0]
        lo = o + np.array([cx, cy]) * B - margin * L
        hi = o + np.array([cx + 1, cy + 1]) * B + margin * L
        cand = [fcell[q] for q in (int(GL.encode_keys(np.array([[cx + dx, cy + dy]]))[0]) for dx in (-1, 0, 1)
                                   for dy in (-1, 0, 1)) if q in fcell]
        cand = np.sort(np.concatenate(cand))
        F = cand[((Z[cand] >= lo) & (Z[cand] < hi)).all(1)]
        if len(F):
            out.append(F)
            cells.append((int(cx), int(cy)))
    return out, cells


def supercell_factor(head, target=1024, margin=0.25):
    """The smallest power of two b such that super-cells of b x b lattice cells hold on average >= target features in their
    extended boxes (estimated from the landmark count per occupied lattice cell)."""
    o = np.asarray(head.origin, np.float64)
    ck = _cell_keys(head.Z.cpu().numpy(), float(head.L), o)
    per = head.m / max(len(np.unique(ck)), 1)
    b = 1
    while (1 + 2 * margin / b) ** 2 * b * b * per < target and b < 1 << 12:
        b *= 2
    return b


class Schwarz:
    """One-level overlapping additive Schwarz approximation of (G_0 + s I)^-1 inside the Kronecker form X -> M_s(X) N~^-1
    (single shift s = lambda / mu_g per fit, as ShiftedCholesky), never forming G_0. Subdomains are super-cells of b x b
    lattice cells (b = 1 at 2,048-512 m; larger at fine lengths so that a subdomain holds ~1,000 features); subdomain c
    holds every feature (of any window) whose landmark lies in the super-cell extended by `margin` L on each side, so the
    cancelling cross-window representations of overlapping windows (the near-null space that defeats window-block Jacobi)
    lie inside subdomains. Its local matrix is the principal submatrix of the centred, whitened G_0 + s I on those
    features, accumulated from the rows within `reach` L of the extended box (whitened rows by whitened_pairs; farther rows
    see these features only through the centring, added as W_out c~ c~^T, so the local matrix stays positive semidefinite
    before the shift), factored by Cholesky in float64. M_s(X) = sum_c R_c^T A_c^-1 R_c X, applied in batches of equal
    padded size. Local matrices are assembled and factored per fit (they depend on s); memory sum_c |F_c|^2 float64 on
    store_device. Measured on the smoke (12 km, 250 m, 6,000 features, 1,500 rows), PCG on (G_0 + s I) to 1e-10 at
    s / ||G_0|| = 1e-2 ... 1e-8: margin 0.25: 23-52 iterations, 0.125: 22-157, 0.375: up to 60, 0.5: up to 68, window-block
    Jacobi 140 to > 5,000; a coarse space [c~, p] changed them by <= 10 % and is not used."""
    kind = 'schwarz'

    def __init__(self, head, layout, stats, margin=0.25, reach=0.25, b=1, store_device=None, block_elems=BLOCK_ELEMS,
                 log=_log, check=None, store_dtype=F64):
        self.head, self.lay, self.log, self.check = head, layout, log, check
        self.sdt = store_dtype
        self.dev = head.device
        self.store = torch.device(store_device or self.dev)
        self.margin, self.reach, self.b, self.block = float(margin), float(reach), int(b), int(block_elems)
        self.w = (stats['trc'] / stats['tr0']).to(self.dev)
        self.W = float(stats['sw'])
        self.ct = head.from_rows(head.center_raw[:, None])[:, 0]
        self.win_of = torch.repeat_interleave(torch.arange(head.n_windows, device=self.dev), head.ksize)
        B, o, L = _supercell(head, b), np.asarray(head.origin, np.float64), float(head.L)
        t = time.time()
        self.subs, cells = subdomains(head, self.margin, self.b)
        cxy = layout.c.cpu().numpy()
        rk = _cell_keys(cxy, B, o)
        order = np.argsort(rk, kind='stable')
        uk, st_, cnt = np.unique(rk[order], return_index=True, return_counts=True)
        rcell = {int(k): order[a:a + n] for k, a, n in zip(uk, st_, cnt)}
        self.rows = []
        for (cx, cy) in cells:
            rlo = o + np.array([cx, cy]) * B - (self.margin + self.reach) * L
            rhi = o + np.array([cx + 1, cy + 1]) * B + (self.margin + self.reach) * L
            cand = [rcell[q] for q in (int(GL.encode_keys(np.array([[cx + dx, cy + dy]]))[0]) for dx in (-1, 0, 1)
                                       for dy in (-1, 0, 1)) if q in rcell]
            cand = np.sort(np.concatenate(cand)) if cand else np.zeros(0, np.int64)
            self.rows.append(cand[((cxy[cand] >= rlo) & (cxy[cand] < rhi)).all(1)])
        sizes = np.array([len(F) for F in self.subs])
        self.bytes = int((8 if store_dtype == F64 else 4) * (_bucket(sizes) ** 2).sum())
        self.lam, self.s = None, None
        # unshifted local matrices kept across ridges (host float64, same bytes as float64 factors) when GRAM_KEEP and the
        # host budget allows at the first assembly; a ridge change then re-factors the stored matrix plus its shift
        # (identical values to a rebuild: the assembly is deterministic) instead of a full pass over the rows per subdomain
        self.grams, self.grams_bytes = None, int(8 * (sizes ** 2).sum())
        self.keep = GRAM_KEEP
        log(f'Schwarz: {len(self.subs)} subdomains (super-cells of {b} x {b} cells, margin {margin} L, reach {reach} L), '
            f'sizes {sizes.min()}..{sizes.max()} (mean {sizes.mean():.0f}), overlap {sizes.sum() / head.m:.2f} x, factors '
            f'{self.bytes / 2 ** 30:.2f} GiB on {self.store}, rows per region mean {np.mean([len(r) for r in self.rows]):.0f} '
            f'({time.time() - t:.1f} s)')

    def _refactor(self, s):
        """Factors from the stored unshifted local matrices plus shift s (no pass over the rows)."""
        t = time.time()
        self._prepare_factor_buckets()
        for i, G0 in self.grams.items():
            G = G0.to(self.dev, F64, copy=True)
            G.diagonal().add_(s)
            Rf, info = torch.linalg.cholesky_ex(G)
            del G
            if int(info) != 0:
                raise torch.linalg.LinAlgError(f'Schwarz subdomain {i}: local matrix not positive definite')
            self._store_factor(i, Rf)
            del Rf
        self.seconds_assembly = time.time() - t
        self.reused_grams = True
        return self.seconds_assembly

    def _prepare_factor_buckets(self):
        self.buckets = {}  # old ridge factors are no longer used
        m = int(self.head.m)
        groups = {}
        for i, F in enumerate(self.subs):
            S = int(_bucket(np.array([len(F)]))[0])
            groups.setdefault(S, []).append(i)
        self.factor_slots = {}
        for S, ids in groups.items():
            idx = np.full((len(ids), S), m, np.int64)
            for j, i in enumerate(ids):
                idx[j, :len(self.subs[i])] = self.subs[i]
                self.factor_slots[i] = (S, j)
            self.buckets[S] = (torch.as_tensor(idx, device=self.store),
                               torch.empty((len(ids), S, S), dtype=self.sdt, device=self.store))

    def _store_factor(self, i, factor):
        S, j = self.factor_slots[i]
        dst = self.buckets[S][1][j]
        n = factor.shape[0]
        if n < S:
            dst.zero_()
            dst.diagonal().fill_(1.0)
        dst[:n, :n].copy_(factor)

    def assemble(self, s):
        if self.grams is not None:
            return self._refactor(s)
        hd, lay, dev = self.head, self.lay, self.dev
        m = int(hd.m)
        t = time.time()
        self.buckets = {}
        host_factor_reserve = self.bytes if self.store.type == 'cpu' else 0
        keep = self.keep and _host_available() > int(1.5 * self.grams_bytes) + host_factor_reserve
        grams = {} if keep else None
        if self.keep and not keep:
            self.log(f'Schwarz: unshifted local matrices not kept ({self.grams_bytes / 2 ** 30:.1f} GiB would exceed the host '
                     f'budget {_host_available() / 2 ** 30:.1f} GiB); rebuilt per ridge')
        posF = torch.full((m,), -1, dtype=torch.int64, device=dev)
        want = torch.zeros(hd.n_windows, dtype=torch.bool, device=dev)
        kmax = int(hd.ksize.max())
        self._prepare_factor_buckets()
        for i, (F, rows) in enumerate(zip(self.subs, self.rows)):
            n = len(F)
            Ft = torch.as_tensor(F, device=dev)
            posF[Ft] = torch.arange(n, device=dev)
            want[:] = False
            want[self.win_of[Ft]] = True
            ctF = self.ct[Ft]
            G = torch.zeros(n, n, dtype=F64, device=dev)
            w_in = 0.0
            nnz_row = max(1.0, lay.nnz / max(lay.n, 1))
            step = max(1, int(self.block // max(n, nnz_row, kmax)))
            for a in range(0, len(rows), step):
                if self.check is not None:
                    self.check()
                r = torch.as_tensor(rows[a:a + step], device=lay.c.device)
                c, g = lay.c[r].to(dev), lay.g[r].to(dev)
                prow, pwin, poff, pk, vals = whitened_pairs(hd, c, want, self.block)
                Phi = (-ctF).expand(len(r), n).clone()
                if len(prow):
                    er = torch.repeat_interleave(prow, pk)
                    ef = torch.repeat_interleave(hd.off[pwin] - poff, pk) + torch.arange(len(vals), device=dev)
                    pos = posF[ef]
                    ok = pos >= 0
                    Phi.index_put_((er[ok], pos[ok]), vals[ok], accumulate=True)
                G.addmm_(Phi.T, g[:, None] * Phi)
                w_in += float(g.sum())
            G += (self.W - w_in) * torch.outer(ctF, ctF)
            G = 0.5 * (G + G.T)
            if grams is not None:
                grams[i] = G.to('cpu', F64, copy=True)          # unshifted, host float64
            G.diagonal().add_(s)
            Rf, info = torch.linalg.cholesky_ex(G)
            del G
            if int(info) != 0:
                raise torch.linalg.LinAlgError(f'Schwarz subdomain {i}: local matrix not positive definite')
            posF[Ft] = -1
            self._store_factor(i, Rf)
            del Rf
        self.grams = grams
        self.reused_grams = False
        self.seconds_assembly = time.time() - t
        return self.seconds_assembly

    def set(self, rp, lam):
        mu, V = n_tilde(rp, self.w, self.dev)
        if self.lam != float(lam):
            s, _ = _shift(mu, lam)
            sec = self.assemble(s)
            self.lam, self.s = float(lam), s
            self.log(f'Schwarz local factors {"re-factored from the kept local matrices" if self.reused_grams else "assembled"} '
                     f'at shift {s:.3e} (lambda {lam:g}, N~ eigenvalues {float(mu.min()):.3e} .. {float(mu.max()):.3e}) in {sec:.1f} s')
        _, mc = _shift(mu, lam)
        self.Ninv = (V / mc[None, :]) @ V.T

    def __call__(self, Y):
        dv = Y.device
        X = torch.cat([(Y.to(self.dev) @ self.Ninv), torch.zeros(1, Y.shape[1], dtype=F64, device=self.dev)]).to(
            self.store, self.sdt)
        out = torch.zeros_like(X)
        for S, (idx, R) in self.buckets.items():
            step = max(1, (1 << 27) // (S * S))
            for a in range(0, idx.shape[0], step):
                ii = idx[a:a + step]
                Rb = R[a:a + step]
                Zb = torch.linalg.solve_triangular(Rb.mT, torch.linalg.solve_triangular(Rb, X[ii], upper=False), upper=True)
                out.index_add_(0, ii.reshape(-1), Zb.reshape(-1, X.shape[1]))
        return out[:-1].to(dv, F64)


def _host_available():
    """Bytes this process may still take on the host: MemAvailable bounded by the cgroup's remaining memory (Codex adapter rule)."""
    try:
        avail = int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    except (ValueError, OSError):
        return 0
    try:
        cap = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if cap != 'max':
            avail = min(avail, max(0, int(cap) - int(Path('/sys/fs/cgroup/memory.current').read_text())))
    except (OSError, ValueError):
        pass
    return avail


def _bucket(sizes):
    """Padded sizes of the batched local solves: the next of 2^(k/4) (at most 19 % padding per side)."""
    sizes = np.maximum(np.asarray(sizes, np.float64), 1.0)
    return np.ceil(2.0 ** (np.ceil(4.0 * np.log2(sizes) - 1e-9) / 4.0)).astype(np.int64)


# ============================================================================================================ start
def init_D_statistics(C, b, r, exclude=None, oversample=8, power=1, purpose=H.SVD_PURPOSE, probes=8):
    """geo_heads.init_D with its products from the exact statistic C_b = sum g phi h^T (C^T Om = sum g h (phi^T Om)^T and
    C Q = sum g phi (Q^T h)^T, the same sums regrouped): same probes, purpose tags, power iterations, ordering and records."""
    m_b, K = C.shape
    dev = C.device
    k = min(K - (0 if exclude is None else exclude.shape[1]), int(r) + int(oversample))
    r = min(int(r), k)
    out = (lambda Y: Y) if exclude is None else (lambda Y: Y - exclude @ (exclude.T @ Y))
    Ct = lambda Om: out(C.T @ Om)
    Cm = lambda Qm: C @ out(Qm)
    tag = f'{purpose}|head={b}|m={m_b}|k={k}|excl={0 if exclude is None else exclude.shape[1]}'
    Om = torch.as_tensor(H.gaussian(tag, (m_b, k)), dtype=F64, device=dev)
    Y = Ct(Om)
    for _ in range(int(power)):
        Qm = torch.linalg.qr(Y)[0]
        Y = Ct(Cm(Qm))
    Qm = torch.linalg.qr(Y)[0]
    Bm = Cm(Qm)
    ev, Vv = torch.linalg.eigh(Bm.T @ Bm)
    order = torch.argsort(ev, descending=True)
    sv = ev[order].clamp(min=0).sqrt()
    D = torch.linalg.qr(out(Qm @ Vv[:, order[:r]]))[0]
    probe = torch.as_tensor(H.gaussian(tag + '|residual', (m_b, int(probes))), dtype=F64, device=dev)
    Yp = Ct(probe)
    res = float(((Yp - D @ (D.T @ Yp)) ** 2).sum() / (Yp ** 2).sum().clamp(min=1e-300))
    return D, dict(head=b, rank=r, purpose=tag, oversample=int(oversample), power=int(power), singular_values=sv.tolist(),
                   residual=res, probes=int(probes), excluded=0 if exclude is None else int(exclude.shape[1]))


def starting_directions(problem, stats, ranks, purpose, root, mode='streamed', log=_log):
    """geographic.starting_directions for this route: init_D's start (D0 None), stored once per training cache, features,
    ranks and purpose (geographic.start_identity of the streamed problem) under `root` and reused by every ridge, stored
    only when two computations agree within geographic.START_AGREE_TOL (geographic.start_agreement). mode 'streamed': the
    first computation is geo_heads.init_D itself (streamed passes over the rows, its values are stored), the second the same
    algorithm on the statistic C (init_D_statistics), so agreement also checks C against the rows; 'statistics': two
    statistics computations (cheap). A third computation is made on a disagreement (the start guard). Returns (D0, record)."""
    from . import geographic as GEO
    ranks = GEO._fit_ranks(problem, ranks)
    ident = GEO.start_identity(problem, ranks, purpose)
    key = GEO.digest(ident)
    D, rec = GEO._read_start(root, key, ranks, problem)
    if D is not None:
        log(f'starting directions {key[:12]} reused')
        return D, dict(route='init_store', cached=True, key=key, sha256=rec['sha256'], info=rec['info'],
                       confirmation=rec.get('confirmation'))
    if rec == 'unconfirmed':
        raise RuntimeError(f'starting directions {key[:12]} are recorded as unconfirmed (computations disagreed)')
    kinds = (['streamed', 'statistics', 'streamed'] if mode == 'streamed' else ['statistics'] * 3)
    if stats.get('C') is None:                           # C-free mode: init_D itself, until two computations agree
        kinds = ['streamed'] * 3
    runs, checks, spent, pair = [], [], [], None
    t = time.time()
    for kind in kinds:
        t1 = time.time()
        if kind == 'streamed':
            runs.append(GEO._compute_start(problem, ranks, purpose))
        else:
            Ds, info = [], []
            for b, r in enumerate(ranks):
                d, i = init_D_statistics(stats['C'].to(problem.dev), b, r, purpose=purpose)
                Ds.append(d)
                info.append(i)
            runs.append((Ds, info))
        spent.append(time.time() - t1)
        log(f'starting directions {key[:12]}: computation {len(runs) - 1} ({kind}) in {spent[-1]:.1f} s')
        for i in range(len(runs) - 1):
            c = dict(GEO.start_agreement(runs[i], runs[-1]), pair=[i, len(runs) - 1], kinds=[kinds[i], kind])
            checks.append(c)
            if c['agree']:
                pair = c['pair']
                break
            log(f'starting directions {key[:12]}: computations {i} and {len(runs) - 1} disagree ({GEO._worst(c)})')
        if pair is not None:
            break
    seconds = time.time() - t
    conf = dict(agree=pair is not None, pair=pair, computations=len(runs), tol=GEO.START_AGREE_TOL, checks=checks,
                compute_seconds=spent, kinds=kinds[:len(runs)], route=VERSION)
    if pair is None:
        from .store import atomic_json
        f, m = GEO._start_files(root, key)
        atomic_json(m, dict(key=key, identity=ident, status='unconfirmed', confirmation=conf,
                            info=[x[1] for x in runs], written=time.strftime('%Y-%m-%d %H:%M:%S')))
        raise RuntimeError(f'starting directions {key[:12]}: {len(runs)} computations disagree pairwise')
    D, info = runs[pair[0]]
    stored = GEO._write_start(root, key, ident, D, info, seconds, conf)
    worst = max(max(h.get(k, 0.0) for k in ('gram', 'singular_values', 'residual_norm')) for h in checks[-1]['heads'])
    log(f'starting directions {key[:12]}: computations {pair} ({conf["kinds"][pair[0]]}, {conf["kinds"][pair[1]]}) agree '
        f'(largest measure {worst:.2e}); stored')
    return D, dict(route='init_store', cached=False, key=key, sha256=stored['sha256'], info=info, seconds=seconds,
                   confirmation=conf)


# ============================================================================================================ L solve
class RankProblem(H.RankProblem):
    """geo_heads.RankProblem whose step_D can take the D-step statistics of this route (the dict made by LSolver.dstats);
    everything else (set_D, _Ng, operator, rhs, value, step_D, d_value) is geo_heads' code."""

    def d_stats_reduced(self, stats, Ls):
        if isinstance(stats, dict) and stats.get('kind') == 'large-d-stats':
            return stats
        return super().d_stats_reduced(stats, Ls)


def proj_h(rp):
    """RankProblem.proj (D^T h of every row, host float64) by a pass over h alone, in the problem's blocks: the same values
    (the same block products h @ D), without building feature rows."""
    p = rp.p
    out = np.empty((p.cache.N, int(rp.cols[-1])))
    for a in range(0, p.cache.N, p.chunk):
        if p.check is not None:
            p.check()
        blk = p.cache.chunk(slice(a, min(p.cache.N, a + p.chunk)), p.dev, need_h=True)
        out[a:a + blk['h'].shape[0]] = (blk['h'] @ rp.Dc).cpu().numpy()
    return out


def value_at_zero(problem):
    """RankProblem.value(L = 0)['E'] without a pass over the feature rows: f = 0 makes every fit term exactly 0 and the
    penalty 0, so E = sum over the problem's blocks of float(sum g d1), accumulated in its block order."""
    d1 = 0.0
    for a in range(0, problem.cache.N, problem.chunk):
        blk = problem.cache.chunk(slice(a, min(problem.cache.N, a + problem.chunk)), problem.dev, need_h=False)
        d1 += float((blk['g'] * blk['d1']).sum())
    return d1 + 0.0 + 0.0


class LSolver:
    """L solves at fixed D on the exact reduced operator (Operator) with the Kronecker preconditioner."""

    def __init__(self, op, stats, precond, lam, tol=H.L_TOL, inner_tol=INNER_TOL, maxiter=PCG_MAXITER, check=None,
                 log=_log, precision=PRECISION_DEFAULT):
        self.op, self.st, self.P, self.lam = op, stats, precond, float(lam)
        self.tol, self.inner, self.maxiter, self.check, self.log = float(tol), float(inner_tol), int(maxiter), check, log
        self.precision = precision
        # mixed-precision accounting of this fit (sticky float64 fallback: `off` holds the reason once anything failed)
        self.mixed = dict(policy=precision, off=None, solves_mixed=0, solves_float64=0, corrections=0, inner_iterations=0,
                          fp32_passes=0, fallbacks=0, fallback_reasons=[])
        self.last = None                                 # (L, D-step sums) of the latest accepted fresh pass
        self.hs = None if stats.get('C') is not None else HStream(stats['cache'], op.lay, op.head.device)
        self._rhs = None

    def rhs(self, rp):
        if self.hs is None:
            return self.st['C'] @ rp.D[0]
        key = H.tensors_sha(rp.Dc)
        if self._rhs is None or self._rhs[0] != key:
            self._rhs = (key, self.op.rhs_pass(self.hs.hD(rp.Dc), self.check))
        return self._rhs[1]

    def q(self, b, x, Ax):
        return self.st['sd1'] - 2.0 * _dot(b, x) + _dot(x, Ax)

    def _precision_record(self):
        return dict({k: v for k, v in self.mixed.items() if k != 'fallback_reasons'},
                    fallback_reasons=list(self.mixed['fallback_reasons'][-5:]))

    def solve(self, rp, b, x0):
        """The L solve: the registered float64 PCG (_solve_f64), or, under precision='mixed' while no failure has occurred
        in this fit, float32 correction solves with float64 residuals (_solve_mixed); any failure there runs _solve_f64
        from the ORIGINAL incumbent x0 and keeps float64 for the rest of the fit. The returned residual, objective and
        D-step sums always come from a fresh float64 pass at the returned x."""
        if (self.precision == 'mixed' and self.mixed['off'] is None and getattr(self.op, 'mode', None) == 'dense'
                and hasattr(self.op, 'apply32') and self.op.head.device.type == 'cuda'):
            try:
                out = self._solve_mixed(rp, b, x0)
            except (RuntimeError, MemoryError) as error:
                self._mixed_off(f'{type(error).__name__}: {str(error)[:200]}')
                error.__traceback__ = None
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                out = None
            if out is not None:
                return out
        elif self.precision == 'mixed' and self.mixed['off'] is None:
            self._mixed_off('unsupported route or device (mode %s, device %s)' % (getattr(self.op, 'mode', None),
                                                                                 self.op.head.device.type))
        x, Ax, sx, rec = self._solve_f64(rp, b, x0)
        self.mixed['solves_float64'] += 1
        rec['precision'] = self._precision_record()
        return x, Ax, sx, rec

    def _mixed_off(self, reason):
        self.mixed['off'] = reason
        self.mixed['fallbacks'] += 1
        self.mixed['fallback_reasons'].append(reason)
        self.log(f'mixed precision off for this fit: {reason}; float64 solves from the original incumbent')

    def _pcg32(self, rp, r0, tol):
        """Approximate correction A dx = r0 by PCG on the float32 operator (apply32), the preconditioner fixed and linear,
        dx/p/r kept in float64, at most MIXED_INNER_MAX iterations to `tol` on the recursive residual (never accepted as
        such). Returns (dx, iterations, ok, reason)."""
        lam = self.lam
        bn = H._nrm(r0)
        if not (math.isfinite(bn) and bn > 0):
            return None, 0, False, 'nonfinite or zero correction right-hand side'
        x, r = torch.zeros_like(r0), r0.clone()
        z = self.P(r)
        p = z.clone()
        rz = _dot(r, z)
        if not (math.isfinite(rz) and rz > 0):
            return None, 0, False, f'nonpositive r.z at the correction start ({rz:.3e})'
        k, rel = 0, 1.0
        while k < MIXED_INNER_MAX and rel > tol:
            Ap = self.op.apply32(p, rp, lam, check=self.check)
            den = _dot(p, Ap)
            if not (math.isfinite(den) and den > 0):
                return None, k, False, f'nonpositive denominator in the float32 PCG ({den:.3e})'
            alpha = rz / den
            x.add_(p, alpha=alpha)
            r.sub_(Ap, alpha=alpha)
            z = self.P(r)
            rz_new = _dot(r, z)
            if not math.isfinite(rz_new):
                return None, k, False, 'nonfinite float32 iterate'
            k += 1
            rel = H._rel(H._nrm(r), bn)
            if rz_new <= 0:                               # the float32 floor: stop this correction, the float64 residual judges
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        if not bool(torch.isfinite(x).all()):
            return None, k, False, 'nonfinite correction'
        return x, k, True, None

    def _solve_mixed(self, rp, b, x0):
        """Mixed-precision L solve: float64 residual r = b - A64(x); float32 correction solves (MIXED_SCHEDULE, at most
        MIXED_CORRECTIONS); after each correction the master x (float64) is updated and the residual, objective and D-step
        sums recomputed by the exact float64 operator pass; done when the float64 relative residual meets inner_tol
        (1e-12, the registered inner target). None (caller falls back) on any failure."""
        lam, t0, p0 = self.lam, time.time(), self.op.passes
        p32_0 = getattr(self.op, 'passes32', 0)
        bn = H._nrm(b)
        self.P.set(rp, lam)
        x = torch.zeros_like(b) if x0 is None else x0.clone()
        Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
        q_inc = self.q(b, x, Ax)
        r = b - Ax
        rel = H._rel(H._nrm(r), bn)
        hist, its, corr = [rel], 0, 0
        if not math.isfinite(rel):
            self._mixed_off('nonfinite float64 residual at the start')
            return None
        for tol_c in MIXED_SCHEDULE[:MIXED_CORRECTIONS]:
            if rel <= self.inner:
                break
            dx, k, ok, why = self._pcg32(rp, r, tol_c)
            its += k
            if not ok:
                self._mixed_off(why)
                return None
            x = x + dx
            Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
            r = b - Ax
            new = H._rel(H._nrm(r), bn)
            hist.append(new)
            corr += 1
            if not (math.isfinite(new) and new < rel):
                self._mixed_off(f'correction {corr} did not reduce the float64 residual ({rel:.2e} -> {new:.2e})')
                return None
            rel = new
        if rel > self.inner:
            self._mixed_off(f'correction bound exhausted: float64 residual {rel:.2e} > {self.inner:.0e} after {corr} corrections')
            return None
        self.mixed['solves_mixed'] += 1
        self.mixed['corrections'] += corr
        self.mixed['inner_iterations'] += its
        self.mixed['fp32_passes'] += getattr(self.op, 'passes32', 0) - p32_0
        e = self.q(b, x, Ax)
        if not math.isfinite(e) or (math.isfinite(q_inc) and e > q_inc + 1e-12 * max(1.0, abs(q_inc))):
            self._mixed_off('float64 objective failed the incumbent check after mixed corrections')
            return None
        return x, Ax, sx, dict(iterations=its, true_residual=rel, history=hist, objective=e, objective_incumbent=q_inc,
                               passes=self.op.passes - p0, fp32_passes=getattr(self.op, 'passes32', 0) - p32_0,
                               seconds=time.time() - t0, inner_tol=self.inner,
                               preconditioner=getattr(self.P, 'kind', 'kronecker-eigh'), corrections=corr,
                               precision=self._precision_record())

    def _solve_f64(self, rp, b, x0):
        """PCG from x0 (None: 0) to inner_tol on the true residual (restarted from the iterate when the recursive one
        claims it). Returns (x, A x and D-step sums from the fresh pass at x, record). The registered float64 solve."""
        lam, t0, p0 = self.lam, time.time(), self.op.passes
        bn = H._nrm(b)
        self.P.set(rp, lam)
        if x0 is None:
            x, Ax, sx = torch.zeros_like(b), torch.zeros_like(b), None
        else:
            x = x0.clone()
            Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
        q_inc = self.q(b, x, Ax)
        r = b - Ax
        rel = H._rel(H._nrm(r), bn)
        it, hist, breakdowns = 0, [rel], []
        for restart in range(PCG_RESTARTS + 1):
            if rel <= self.inner or it >= self.maxiter:
                break
            z = self.P(r)
            p = z.clone()
            rz = _dot(r, z)
            rec_rel = rel
            while it < self.maxiter and rec_rel > self.inner:
                Ap, _ = self.op.apply(p, rp, lam, check=self.check)
                curvature = _dot(p, Ap)
                if not (math.isfinite(rz) and rz > 0 and math.isfinite(curvature) and curvature > 0):
                    breakdowns.append(dict(iteration=it, restart=restart, rz=rz, curvature=curvature))
                    self.log(f'PCG breakdown at iteration {it}: rz={rz!r}, curvature={curvature!r}; refresh true residual')
                    break
                alpha = rz / curvature
                if not math.isfinite(alpha):
                    breakdowns.append(dict(iteration=it, restart=restart, alpha=alpha))
                    break
                x.add_(p, alpha=alpha)
                r.sub_(Ap, alpha=alpha)
                it += 1
                rec_rel = H._rel(H._nrm(r), bn)
                if not math.isfinite(rec_rel) or rec_rel <= self.inner:
                    break
                z = self.P(r)
                rz_new = _dot(r, z)
                if not (math.isfinite(rz_new) and rz_new > 0):
                    breakdowns.append(dict(iteration=it, restart=restart, rz=rz_new))
                    break
                p = z + (rz_new / rz) * p
                rz = rz_new
            Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
            r = b - Ax
            new = H._rel(H._nrm(r), bn)
            hist.append(new)
            self.log(f'PCG refresh after {it} iterations: true residual {new:.3e}, target {self.inner:.1e}, restart {restart}')
            stalled = restart > 0 and not new <= 0.5 * rel
            rel = new
            if stalled or not math.isfinite(rel):
                break
        if sx is None:                                    # x0 = 0 and b = 0 (nothing to solve): the stats at 0
            Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
        e = self.q(b, x, Ax)
        return x, Ax, sx, dict(iterations=it, true_residual=rel, history=hist, objective=e, objective_incumbent=q_inc,
                               passes=self.op.passes - p0, seconds=time.time() - t0, inner_tol=self.inner,
                               breakdowns=breakdowns, preconditioner=getattr(self.P, 'kind', 'kronecker-eigh'))

    def dstats(self, rp, L, sx):
        """RankProblem.d_stats_reduced's statistics at L: Hs = C^T L, GG, GGc from the fresh pass at L, d1, penalty."""
        Hs = self.st['C'].T @ L if self.hs is None else self.hs.Hs(sx['F'], self.op.lay.g.to(L.device))
        return dict(kind='large-d-stats', Hs=Hs, GG=sx['GG'], GGc=sx['GGc'], d1=float(self.st['sd1']),
                    pen=float((L * L).sum()))

    def stats_L(self, rp, Lin):
        """A cycle's L (geo_heads._stats_L's role): accepted on the true residual of the exact operator <= tol and a finite
        statistics objective not above the incumbent's (1e-12 relative)."""
        b = self.rhs(rp)
        x, Ax, sx, rec = self.solve(rp, b, Lin)
        e, e_inc = rec['objective'], rec['objective_incumbent']
        ok = math.isfinite(e) and (not math.isfinite(e_inc) or e <= e_inc + 1e-12 * max(1.0, abs(e_inc)))
        self.last = (x, sx)
        return x, dict(rec, accepted=bool(rec['true_residual'] <= self.tol and ok), dense_residual=rec['true_residual'],
                       objective_not_above_incumbent=bool(ok))

    def streamed(self, rp, Lin):
        """A streamed-verified L solve (geo_heads.LSolver's role at cycle 0 and the final refresh): the statistics solve, then
        the fresh streamed relative residual ||rhs - RankProblem.operator(L)|| / ||rhs|| with rhs recomputed by
        RankProblem.rhs, refined against the streamed residual (geo_heads.REFINE_STEPS; corrections solved on the exact
        operator) and converged only when it meets tol and RankProblem.value(L) is not above the incumbent's."""
        lam, t0 = self.lam, time.time()
        b = self.rhs(rp)
        x, Ax, sx, rec = self.solve(rp, b, Lin)
        if rp._cached():
            rp._proj = proj_h(rp)
        rhs_s = rp.rhs()[0]
        bn = H._nrm(rhs_s)
        hist, best, steps = [], None, []
        for step in range(H.REFINE_STEPS + 1):
            r = rhs_s - rp.operator([x], lam)[0]
            rel = H._rel(H._nrm(r), bn)
            hist.append(rel)
            if best is None or rel < best[1] or not math.isfinite(best[1]):
                best = (x, rel)
            if rel <= self.tol or not math.isfinite(rel) or step == H.REFINE_STEPS or (step and not rel <= 0.5 * hist[-2]):
                break
            dx, _, _, rr = self.solve(rp, r, None)
            steps.append(dict(iterations=rr['iterations'], true_residual=rr['true_residual']))
            x = x + dx
        x, rel = best
        if steps:                                          # x moved: its own fresh pass for the objective and D-step sums
            Ax, sx = self.op.apply(x, rp, lam, stats=True, check=self.check, keep_f=self.hs is not None)
        q = self.q(b, x, Ax)
        e_new = rp.value([x], lam)['E']
        e_inc = value_at_zero(rp.p) if Lin is None else rp.value([Lin], lam)['E']
        comparable = math.isfinite(e_inc)
        ok = math.isfinite(e_new) and (not comparable or e_new <= e_inc + 1e-12 * max(1.0, abs(e_inc)))
        conv = bool(rel <= self.tol and ok)
        self.last = (x, sx)
        info = dict(route='large', converged=conv, status='converged' if conv else 'numerically_incomplete',
                    streamed_residual=rel, refinement=hist, refinement_solves=steps, tol=self.tol, rhs_norm=bn,
                    objective=e_new, objective_incumbent=e_inc, objective_not_above_incumbent=bool(ok),
                    objective_incumbent_finite=comparable, objective_dense=q, objective_dense_incumbent=rec['objective_incumbent'],
                    rhs_statistics_gap=H._rel(H._nrm(b - rhs_s), bn), pcg=rec, seconds=time.time() - t0,
                    lambda_f=lam, solver=VERSION)
        return x, info


# ============================================================================================================ fit
def fit_large(problem, head, stats, layout, precond, lam, ranks, D0, L0=None, inits=None, d_iters=20, rel_stop=1e-9,
              tol=H.L_TOL, inner_tol=INNER_TOL, cap=H.STATS_CYCLES, purpose=H.SVD_PURPOSE, state=None, check=None,
              log=_log, operator='dense', block_elems=BLOCK_ELEMS, precision=PRECISION_DEFAULT):
    """geo_heads._fit_statistics (fit_rank's statistics path) with this route's L solves: cycle 0's L by LSolver.streamed
    at D0 (D0 kept as given, fit_rank's D0 branch), every D step by geo_heads.RankProblem.step_D with this route's D-step
    statistics, later cycles' L by LSolver.stats_L, the stopping rule (e_prev - e1 <= rel_stop |e1| or no accepted D step)
    and cap unchanged, the final refresh by LSolver.streamed at the final D, geo_heads._final_verification. Fit-state phases
    and checkpointing as _fit_statistics (geo_heads.FitCheckpoint under its full identity plus this route's settings).
    Returns fit_rank's result dict (route 'large')."""
    K = problem.K
    ranks = [min(int(r), K) for r in ranks]
    if len(ranks) != 1 or len(problem.feats.heads) != 1:
        raise NotImplementedError('the large route fits one head (one length) per fit')
    if ranks[0] >= K:
        raise NotImplementedError('r = H + Q is the unrestricted head (dense route)')
    settings = dict(cycles=20, d_iters=int(d_iters), cg_tol=float(tol), maxiter=None, precond=True, rel_stop=float(rel_stop),
                    purpose=purpose, route='large', cap=int(cap),
                    large=dict(version=VERSION, code=MODULE_SHA, inner_tol=float(inner_tol),
                               preconditioner=getattr(precond, 'kind', 'kronecker-eigh'),
                               margin=getattr(precond, 'margin', None), supercell=getattr(precond, 'b', None),
                               operator=operator, c_free=stats.get('C') is None, precision=precision))
    settings['large']['row_kernel'] = ROW_KERNEL
    settings['large']['compact_csr'] = CSR_CODE if operator == 'csr' else None
    ck = None if state is None else H.FitCheckpoint(state, problem, lam, ranks, D0, L0, settings)
    t_call = time.time()
    saved = None if ck is None else ck.load()
    if saved is None:
        old = D0[0].to(problem.dev, F64)
        if old.shape[1] >= ranks[0]:
            D = [old[:, :ranks[0]]]
            inits = inits or [dict(head=0, rank=ranks[0], kept=True)]
        else:
            # Same residual-subspace rank growth as geo_heads.fit_rank.
            new, info = H.init_D(problem, 0, ranks[0] - old.shape[1], exclude=old, purpose=purpose)
            D, inits = [torch.cat([old, new], 1)], [info]
        Lstart = None
        if L0 is not None:
            Lstart = [torch.cat([L0[0].to(problem.dev, F64), torch.zeros(L0[0].shape[0], D[0].shape[1] - L0[0].shape[1],
                                                                          dtype=F64, device=problem.dev)], 1)[:, :ranks[0]]]
        if ck is not None:
            ck.save('initialized', D=D, L=Lstart, inits=inits, cycle=0, trace=[], e_prev=None, converged=False,
                    reason='cycle budget exhausted')
    else:
        D, inits, Lstart = saved['D'], saved['inits'], saved['L']
    rp = RankProblem(problem, D)
    op = Operator(layout, head, problem.fp.Q) if operator == 'dense' else CompactCSROperator(layout, head, problem.fp.Q, block_elems)
    solve = LSolver(op, stats, precond, lam, tol, inner_tol, check=check, log=log, precision=precision)
    if saved is not None and saved.get('precision_runtime', {}).get('policy') == precision:
        solve.mixed.update(saved['precision_runtime'])
    phase = 'initialized' if saved is None else saved['phase']
    L, trace, e_prev, cyc, first, ver = Lstart, [], None, 0, None, None
    converged, reason, alt_s, alt_n = False, 'cycle budget exhausted', 0.0, 0
    if phase != 'initialized':
        L, trace, e_prev, cyc = saved['L'], list(saved['trace']), saved['e_prev'], int(saved['cycle'])
        first, ver, reason = saved['first'], saved['verification'], saved['reason']
        converged = phase == 'final' and bool(saved['converged'])
        alt_s, alt_n = float(saved['alt_seconds']), int(saved['alt_cycles'])
    Lm = lambda: None if L is None else L[0]

    def stage(ph, write=True):
        if ck is not None:
            ck.stage(ph, D=rp.D, L=L, inits=inits, cycle=cyc, trace=trace, e_prev=e_prev, first=first, verification=ver,
                     converged=converged, reason=reason, alt_seconds=alt_s, alt_cycles=alt_n, route='large', cap=cap, precision_runtime=solve._precision_record())
            if write:
                ck.write()

    try:
        if phase == 'final' and converged:
            rel = H.verify_L(rp, L, lam)
            if not rel <= tol:
                converged, reason = False, f'resumed final L misses its fresh residual ({rel:.2e} > {tol:.0e})'
        if phase == 'initialized' and cap < 1:
            phase = 'done'
        if phase == 'initialized':                      # cycle 0: streamed-verified L at the starting D
            Lin = Lm()
            x, info = solve.streamed(rp, Lin)
            log(f'cycle 0: streamed residual {info["streamed_residual"]:.2e}, E {info["objective"]!r}, '
                f'{info["pcg"]["iterations"]} PCG iterations, {info["seconds"]:.0f} s')
            if not info['converged']:
                e_c, e_i = info['objective'], info['objective_incumbent']
                keep_inc = math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i)
                L = ([Lin.clone()] if Lin is not None else [torch.zeros_like(x)]) if keep_inc else [x]
                trace.append(dict(cycle=0, E_after_L=e_i if keep_inc else e_c, E_after_D=None, d_accepted=0, cg=info,
                                  L_returned='incumbent' if keep_inc else 'candidate', route='streamed'))
                cyc, reason, phase = 1, 'L solve numerically incomplete', 'done'
            else:
                L = [x]
                eL, q0 = info['objective'], info['objective_dense']
                nacc, e0, e1 = rp.step_D(L, lam, d_iters, stats=solve.dstats(rp, x, solve.last[1]))
                first = dict(cycle=0, E_after_L=eL, E_after_D=e1, d_accepted=nacc, cg=info, route='streamed',
                             E_after_L_statistics=q0, objective_statistics_gap=H._rel(abs(eL - q0), abs(eL)),
                             E_before_D_statistics=e0)
                trace.append(first)
                cyc = 1
                if nacc == 0:
                    reason, phase = 'stationary D step', 'verify0'
                else:
                    e_prev, phase = e1, 'stats'
                    stage('stats')
        if phase == 'stats':
            last, rule = time.time(), False
            while cyc < cap:
                if check is not None:
                    check()
                tc = time.time()
                Lin = L
                x, rec = solve.stats_L(rp, Lin[0])
                if not rec['accepted']:
                    e_c, e_i = rec['objective'], rec['objective_incumbent']
                    if math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i):
                        L, which, eL = Lin, 'incumbent', e_i
                    else:
                        L, which, eL = [x], 'candidate', e_c
                    H._trace_add(trace, dict(cycle=cyc, E_after_L=eL, E_after_D=None, d_accepted=0,
                                             dense_residual=rec['dense_residual'], L_returned=which, solve=rec))
                    cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
                    reason, phase = 'L solve numerically incomplete (large route)', 'done'
                    break
                L = [x]
                nacc, e0, e1 = rp.step_D(L, lam, d_iters, stats=solve.dstats(rp, x, solve.last[1]))
                H._trace_add(trace, dict(cycle=cyc, E_after_L=rec['objective'], E_after_D=e1, d_accepted=nacc,
                                         dense_residual=rec['dense_residual'], pcg_iterations=rec['iterations'],
                                         passes=rec['passes'], seconds=round(time.time() - tc, 3)))
                cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
                if e_prev - e1 <= rel_stop * abs(e1) or nacc == 0:
                    rule = True
                    reason = 'stationary D step' if nacc == 0 else 'relative objective convergence'
                    break
                gain, e_prev = (e_prev - e1) / abs(e1), e1
                if time.time() - last >= H.FIT_CHECKPOINT_S:
                    stage('stats')
                    last = time.time()
                    log(f'{cyc} cycles, E {e1!r}, relative gain {gain:.2e}, {alt_s / max(alt_n, 1):.1f} s per cycle '
                        f'({rec["iterations"]} PCG iterations, residual {rec["dense_residual"]:.1e})')
                else:
                    stage('stats', write=False)
            if phase == 'stats':
                phase = 'refresh' if rule else 'done'
                if rule:
                    stage('refresh')
        if phase == 'refresh':
            Lin = L
            x, info = solve.streamed(rp, Lin[0])
            rec = dict(cycle=cyc - 1, final_L=True, cg=info, E_after_L=info['objective'])
            which = 'candidate'
            if not info['converged']:
                e_c, e_i = info['objective'], info['objective_incumbent']
                if math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i):
                    L, which, rec['E_after_L'] = Lin, 'incumbent', e_i
                else:
                    L, rec['E_after_L'] = [x], e_c
                rec['L_returned'] = which
            else:
                L = [x]
            q_f = info['objective_dense' if which == 'candidate' else 'objective_dense_incumbent']
            ver = H._final_verification(info, rec['E_after_L'], q_f, first, tol)
            rec['verification'] = ver
            trace.append(rec)
            log(f'final refresh: streamed residual {info["streamed_residual"]:.2e}, objective gap '
                f'{ver["objective_gap"]:.2e}, verification {"passed" if ver["passed"] else "FAILED " + str(ver["failed"])}')
        elif phase == 'verify0':
            ver = H._final_verification(first['cg'], first['E_after_L'], first['E_after_L_statistics'], first, tol)
        if phase in ('refresh', 'verify0'):
            converged = bool(ver['passed'])
            if not converged:
                reason = f'final streamed verification failed ({ver["failed"]})'
        stage('final')
        value = rp.value(L, lam)
    except Exception as error:
        if ck is not None:
            try:
                ck.write()
            except Exception:
                pass
            if getattr(error, 'checkpoint', 0) is None:
                error.checkpoint = str(ck.path)
        raise
    return dict(L=L, D=rp.D, value=value, trace=trace, init=inits, ranks=rp.ranks, lambda_f=float(lam),
                converged=converged, reason=reason, cycles=cyc, statistics=dict(stats['meta']),
                seconds_total=None if ck is None else ck.seconds(), state=None if ck is None else str(ck.path),
                route='large', cap=int(cap), seconds=time.time() - t_call, verification=ver,
                alternation=dict(cycles=alt_n, seconds=alt_s, seconds_per_cycle=alt_s / alt_n if alt_n else None,
                                 trace_rows=len(trace), trace_policy=H.TRACE_POLICY),
                operator=dict(passes=op.passes, seconds=op.seconds, seconds_per_pass=op.seconds / max(op.passes, 1),
                              compact_csr=op.cache_record() if hasattr(op, 'cache_record') else None,
                              fp32_passes=getattr(op, 'passes32', 0), fp32_seconds=getattr(op, 'seconds32', 0.0)),
                precision=solve._precision_record())


# ============================================================================================================ sizing
MARGINS = (0.25, 0.1875, 0.125)        # Schwarz margins tried, widest first (the smoke: 23-52 / 22-157 iterations)


def plan(head, cache, layout=None, ranks=(8,), device=None, host_bytes=None, device_bytes=None, route=None):
    """Route and memory of one head on one cache, sized from the device (free memory) and the host (free memory, after the
    caches are loaded). Preconditioner: 'eigh' (dense G_0 and its eigendecomposition on the device: the exact Kronecker
    preconditioner), else 'cholesky' (dense G_0 factored in place on the device, one shift per fit, a host copy restores
    it), else 'schwarz' (no G_0: overlapping super-cell subdomains at the widest margin of MARGINS, and super-cell size,
    whose float64 factors fit the device, else the host); `route` forces one. Operator: per-cell dense blocks ('dense')
    up to 20,000 cells, else compressed rows ('csr'). C = sum g phi h^T is held on the device when it takes <= 25 % of it,
    else the C-free mode streams h twice per cycle. Also the streamed verification block size and the work per pass.
    Raises MemoryError when nothing fits."""
    import os
    dev = torch.device(device or head.device)
    m, K, N, R = int(head.m), int(cache.K), int(cache.N), int(sum(ranks))
    if device_bytes is None:
        device_bytes = torch.cuda.mem_get_info(dev)[0] if dev.type == 'cuda' else 0
    if host_bytes is None:
        host_bytes = int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    space = device_bytes if dev.type == 'cuda' else host_bytes
    n_rows = layout.n if layout is not None else N
    nnz = layout.nnz if layout is not None else None
    nnz_row = (nnz / max(n_rows, 1)) if nnz is not None else None
    groups = len(layout.groups) if layout is not None else None
    b = dict(G0=8 * m * m, C=8 * m * K, rows=n_rows * (2 + 1 + 4 + CELLS + R) * 8,
             factors=8 * int(((head.off[1:] - head.off[:-1]).double() ** 2).sum()), blocks=4 * 8 * BLOCK_ELEMS,
             iterates=12 * 8 * m * R)
    c_mode = 'stored' if b['C'] <= 0.25 * space else 'free'
    verify = 0.15 * space
    base = (b['C'] if c_mode == 'stored' else 0) + b['factors'] + b['blocks'] + b['iterates'] + b['rows'] + verify
    room_dev = 0.85 * space - base
    room_host = 0.80 * host_bytes if dev.type == 'cuda' else 0.0
    choice, margin, sb, nsub, smax = None, None, None, None, None
    if route in (None, 'eigh') and 4 * b['G0'] <= room_dev:
        choice = 'eigh'
    elif route in (None, 'cholesky') and b['G0'] <= room_dev and (dev.type != 'cuda' or b['G0'] <= room_host):
        choice = 'cholesky'
    elif route in (None, 'schwarz'):
        room = max(room_dev, room_host)
        tgt = max(64.0, min(4096.0, 0.9 * room / (2.25 * 1.4 * 8.0 * m)))   # subdomain size the factor memory allows
        sdt = 'float64'
        for dt in ('float64', 'float32'):
            for mg in MARGINS:
                b0 = supercell_factor(head, tgt * (2 if dt == 'float32' else 1), mg)
                for bb in sorted({b0, max(1, b0 // 2)}, reverse=True):
                    subs, _ = subdomains(head, mg, bb)
                    sizes = np.array([len(F) for F in subs])
                    fb = int((8 if dt == 'float64' else 4) * (_bucket(sizes) ** 2).sum())
                    b['schwarz_factors'] = fb
                    if fb <= room_dev or fb <= room_host:
                        choice, margin, sb, nsub, smax, sdt = 'schwarz', mg, bb, len(sizes), int(sizes.max()), dt
                        break
                if choice:
                    break
            if choice:
                break
    if choice is None:
        raise MemoryError(f'{m} features: no route fits (dense G_0 {b["G0"] / 2 ** 30:.0f} GiB, Schwarz factors '
                          f'{b.get("schwarz_factors", 0) / 2 ** 30:.0f} GiB at margin {MARGINS[-1]}; device room '
                          f'{room_dev / 2 ** 30:.0f} GiB, host room {room_host / 2 ** 30:.0f} GiB)')
    store = str(dev) if (choice != 'schwarz' or b['schwarz_factors'] <= room_dev) else 'cpu'
    verify_chunk = None
    if nnz_row:
        verify_chunk = int(2 ** max(8, min(15, int(math.floor(math.log2(max(verify / (100.0 * nnz_row), 256)))))))
    return dict(route=choice, schwarz_margin=margin, schwarz_b=sb, schwarz_store=store if choice == 'schwarz' else None,
                schwarz_dtype=sdt if choice == 'schwarz' else None,
                schwarz_subdomains=nsub, schwarz_size_max=smax, operator='dense' if (groups or 0) <= 20000 else 'csr',
                c_mode=c_mode, device=str(dev), device_free=int(device_bytes), host_free=int(host_bytes), features=m,
                K=K, rows=n_rows, rank=R, bytes=b, g0_device=str(dev) if choice in ('eigh', 'cholesky') else None,
                cells=groups, kernel_entries_per_pass=nnz, kernel_entries_per_row=nnz_row, verify_chunk=verify_chunk,
                flops_G0=None if nnz is None else (nnz_row ** 2) * n_rows,
                flops_C=None if nnz is None else 2.0 * nnz * K, flops_pass=None if nnz is None else nnz * (40.0 + 4 * R))


# ============================================================================================================ head fit
def route_identity(inner_tol=INNER_TOL, route='eigh', margin=None, b=None, dtype=None, precision=PRECISION_DEFAULT):
    """The identity this route adds to a fit: version, code, the preconditioner (it changes the iterates' rounding, not the
    system or the acceptance)."""
    from .geo_local_full import MODULE_SHA as FEAT_SHA
    pre = dict(eigh='kronecker-eigh', cholesky='cholesky-shift', schwarz='schwarz')[route]
    out = dict(version=VERSION, code=MODULE_SHA, features_code=FEAT_SHA, inner_tol=float(inner_tol), preconditioner=pre,
               geo_heads=H._CODE_SHA, compact_csr=CSR_CODE)
    if route == 'schwarz':
        out.update(margin=float(margin), reach=0.25, supercell=int(b or 1), factor_dtype=dtype or 'float64')
    if ROW_KERNEL:                                        # the fused row-value implementation (same function; recorded)
        out['row_kernel'] = dict(ROW_KERNEL)
    if precision != PRECISION_DEFAULT:                    # precision policy of the L solves (float64 fallback inside)
        out['precision'] = dict(policy=precision, schedule=list(MIXED_SCHEDULE), inner_max=MIXED_INNER_MAX,
                                corrections_max=MIXED_CORRECTIONS, fallback='float64 from the original incumbent, sticky per fit')
    return out


def head_fit(state, training, selection, head, ranks, lam, directory, purpose=H.SVD_PURPOSE, stats_root=None,
             verify_chunk=None, block_elems=BLOCK_ELEMS, g0_device=None, rows_resident=True, start='streamed', check=None,
             log=_log, cap=H.STATS_CYCLES, share=None, route='eigh', margin=None, schwarz_store=None, schwarz_b=1,
             operator='dense', c_mode='stored', schwarz_dtype='float64', precision=PRECISION_DEFAULT, initial=None):
    """geographic.head_fit for one large head: identity (geographic.fit_identity plus this route), reuse of a recorded
    result after a fresh streamed-residual check (geographic.verify_fit's check at the verification block size), the
    statistics and preconditioner (computed once per training cache and features, reused by every ridge; `share` keeps them
    in memory across calls), confirmed starting directions, fit_large, the selection row losses with the fitted Heads, and
    the result files of head_fit (heads.pt, G.npy, result.json). Returns (Heads, result, losses)."""
    from . import geographic as GEO
    from .store import atomic_json, atomic_npy, fast_identity
    directory = Path(directory)
    stats_root = Path(stats_root) if stats_root is not None else directory.parent / '_large_statistics'
    identity = dict(GEO.fit_identity(training, selection, [head], ranks, lam, purpose, initial=initial),
                    large_route=route_identity(route=route, margin=margin, b=schwarz_b, dtype=schwarz_dtype, precision=precision))
    chunk = int(verify_chunk or 2048)
    r = GEO.reusable_fit(directory, identity)
    if r is not None:
        heads, _ = GEO.load_head(directory / 'heads.pt', state.device)
        if not r['solver_converged']:
            return heads, dict(r, reused=True), np.load(directory / 'G.npy', mmap_mode='r')
        problem = H.HeadProblem(training, state, [head], chunk=chunk, row_cache_bytes=0, check=check)
        rp = RankProblem(problem, heads.D)
        if rp._cached():
            rp._proj = proj_h(rp)
        rel = H.verify_L(rp, heads.L, lam)
        if rel <= H.L_TOL:
            return heads, dict(r, reused=True, reuse_check=dict(fresh_residual=rel, tol=H.L_TOL)), \
                np.load(directory / 'G.npy', mmap_mode='r')
        raise RuntimeError(f'{directory.name}: recorded fit misses its fresh residual ({rel:.2e}); not reused')
    directory.mkdir(parents=True, exist_ok=True)
    t = time.time()
    share = share if share is not None else {}
    problem = H.HeadProblem(training, state, [head], chunk=chunk, row_cache_bytes=0, check=check)
    skey = H.feature_identity(head)['sha256']
    if share.get('key') != (skey, route, margin, schwarz_b, operator, c_mode, schwarz_dtype):
        share.clear()
        share['key'] = (skey, route, margin, schwarz_b, operator, c_mode, schwarz_dtype)
        share['layout'] = RowLayout(training, head, device=head.device, resident=rows_resident, block_elems=block_elems)
        lay = share['layout']
        log(f'rows: {lay.n} with nonzero weight in {len(lay.groups)} cells, {lay.nnz:.3e} kernel entries per pass '
            f'({lay.nnz / max(lay.n, 1):.0f} per row)')
        share['stats'] = statistics(training, head, lay, problem.fp.Q, path=stats_root, g0_device=g0_device, check=check,
                                    log=log, dense_g0=route in ('eigh', 'cholesky'), g0_sweep=route != 'schwarz',
                                    store_C=c_mode == 'stored')
        share['stats']['cache'] = training
        if route == 'eigh':
            share['precond'] = Kronecker(share['stats'], device=g0_device or head.device, path=stats_root, log=log)
        elif route == 'cholesky':
            share['precond'] = ShiftedCholesky(share['stats'], device=g0_device or head.device, log=log)
        else:
            share['precond'] = Schwarz(head, lay, share['stats'], margin=margin, b=schwarz_b, store_device=schwarz_store,
                                       block_elems=block_elems, log=log, check=check,
                                       store_dtype=torch.float32 if schwarz_dtype == 'float32' else F64)
        share['stats']['G0'] = None                        # the preconditioner holds what it needs
    lay, st, P = share['layout'], share['stats'], share['precond']
    if initial is None:
        D0, init_source = starting_directions(problem, st, ranks, purpose, stats_root / 'init', mode=start, log=log)
        L0 = None
    else:
        if len(initial.heads) != 1 or H.feature_identity(initial.heads[0]) != H.feature_identity(head):
            raise ValueError('Large prior must bind the same single feature head')
        D0, L0, init_source = initial.D, initial.L, None
    fit = fit_large(problem, head, st, lay, P, lam, ranks, D0, L0=L0, purpose=purpose, state=directory / 'fit_state',
                    check=check, log=log, cap=cap, operator=operator, block_elems=block_elems, precision=precision)
    init = fit['init'] if init_source is None else init_source['info']
    heads = H.Heads([head], state.H + state.Q, L=fit['L'], D=fit['D'])
    evaluation = H.HeadProblem(selection, state, [head], chunk=chunk, row_cache_bytes=0, check=check)
    losses = evaluation.row_losses(heads)
    known = np.asarray(selection.a['delta'])
    weights = np.asarray(selection.a['weight']) * known
    value = float(weights @ losses / weights.sum())
    converged = fit['converged']
    status = 'converged' if converged else 'numerically_incomplete'
    GEO.save_head(directory / 'heads.pt', heads, dict(identity=identity, trace=fit['trace'], init=init, status=status))
    atomic_npy(directory / 'G.npy', losses)
    result = dict(identity=identity, G_all_known=value, solver_converged=converged, solver_status=status,
                  solver_reason=fit['reason'], cycles=fit['cycles'], fit=fit['value'], trace=fit['trace'], init=init,
                  init_source=init_source, seconds=time.time() - t, seconds_total=fit['seconds_total'],
                  statistics=fit['statistics'], fit_state=fit['state'], ranks=list(ranks), lambda_f=lam, route='large',
                  cycle_cap=fit['cap'], alternation=fit['alternation'], verification=fit['verification'],
                  operator=fit['operator'], precision=fit['precision'], recomputed_from_record=None,
                  files={k: fast_identity(directory / f, full=False) for k, f in [('head', 'heads.pt'), ('losses', 'G.npy')]})
    atomic_json(directory / 'result.json', result)
    return heads, result, losses

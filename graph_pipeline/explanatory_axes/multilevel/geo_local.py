"""Geographic resolution without a national landmark bottleneck (amendment §2): the continuous length schedule and the
geographic ridge range (§2.1), smoothly overlapping local Nyström window features (§2.2), their numerical admission by
omitted local-kernel variance with landmark / pool refinement, and the localization probe (§2.3).

For a length l the lattice has spacing L = 16 l anchored at (0, 0) in EPSG:2056 (CONTRACT local_lattice_factor). With
    h_b(s) = prod_j max(1 - |s_j/L - b_j|, 0),     v_b(s) = h_b(s) / sqrt(sum_a h_a(s)^2),
a coordinate has at most four nonzero windows and sum_b v_b^2 = 1. Each window b that holds fit coordinates has a landmark
hierarchy Z_b (farthest-point traversal of its candidate pool, starting at the smallest coordinate hash, ties
lexicographic), R_b R_b^T = k_l(Z_b, Z_b) + 1e-6 I, and raw features phi_b,raw(s) = v_b(s) k_l(s, Z_b) R_b^-T; phi_raw is
their concatenation over the active windows. The exact localized kernel before the landmark approximation is
k_l(s, t) sum_b v_b(s) v_b(t): positive semidefinite, unit diagonal, an approximation to the Matérn-3/2 k_l. The windows
index overlapping numerical functions, not image bins, map regions or support aggregation: coordinates stay exact, every
window overlap has its own coefficients, and all are fitted jointly (geo_heads.py).

Nothing here is dense in features x (H + Q) or D x features. A head keeps, window-major, the landmarks (m, 2), the
Cholesky factors grouped by window size, and the implicit centring vector; a batch's rows are a CSR matrix of the
UNWHITENED kernel rows v_b(s) k_l(s, Z_b) (at most 4 k_b nonzeros per row), and the whitening is applied to coefficient
blocks once per operator product (to_beta, from_rows), never per observation:
    Phi U = rows.mm(to_beta(U)),      Phi^T Y = from_rows(rows.tmm(Y)).
Rows are centred by the known-coordinate training capture/view mean, kept as the sparse part plus an implicit centring
vector (geo.SparseRows); rows of missing coordinates are zero after centring. Windows are saved in shards (save / load).

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §2 (governs); readings R70, R71 of config.READINGS;
CONTRACT length_schedule, lambda_f_rule, local_lattice_factor, local_landmarks_start, local_pool, audit_panel,
omitted_variance, localization_probe.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import config as C
from . import geo as G
from .hashing import hkeys, stream

F64 = torch.float64
JITTER = G.JITTER
FACTOR = int(C.CONTRACT['local_lattice_factor']['value'])
LANDMARKS = int(C.CONTRACT['local_landmarks_start']['value'])
POOL = int(C.CONTRACT['local_pool']['value'])
AUDIT = int(C.CONTRACT['audit_panel']['value'])
OMITTED = dict(C.CONTRACT['omitted_variance']['value'])          # mean_max .01, mass_share .99, d_max .05
PROBE = dict(C.CONTRACT['localization_probe']['value'])          # 4,096 phases, displacements, 16 directions, max_abs .01
LAMBDA_F_OLD = list(C.CONTRACT['lambda_f_grid']['value'])
POOL_PURPOSE = 'landmark-pool'       # one hash per unique coordinate, shared by every length and window (hashing.hkeys)
PROBE_PURPOSE = 'localization-probe'
COORD_DECIMALS = 3                   # candidate landmark coordinates: the unique fit coordinates at millimetre rounding
KEY_OFF = 1 << 30                    # lattice index offset of the int64 window key (bx + OFF) * 2^31 + (by + OFF)
KEY_SHIFT = 31
CHUNK = 1 << 24                      # elements per batched block operation (memory bound only)
GATHER_K = 128                       # windows up to this size are solved by gathered batches, larger ones window by window
NEGATIVE_TOL = JITTER                # d_l below -jitter is "materially negative" (the algebra check fails); see admission
CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))


# ============================================================================================================ §2.1 schedules
def _positive(x):
    return x is not None and math.isfinite(float(x)) and float(x) > 0


def length_schedule(near_p10, pair_p90):
    """Octave lengths in metres (amendment §2.1): "Set the initial endpoints to powers of two bracketing the 10th percentile
    of positive other-group distance and the 90th percentile of positive random-pair distance, in metres. Include every
    octave between them." Lower endpoint = the largest power of two <= near_p10, upper = the smallest power of two >=
    pair_p90. An endpoint without a positive distance is marked unavailable, and no schedule is formed from it."""
    lo = math.floor(math.log2(float(near_p10))) if _positive(near_p10) else None
    hi = math.ceil(math.log2(float(pair_p90))) if _positive(pair_p90) else None
    lengths = [] if (lo is None or hi is None) else [2.0 ** k for k in range(lo, hi + 1)]
    return dict(lengths=lengths, lower=None if lo is None else 2.0 ** lo, upper=None if hi is None else 2.0 ** hi,
                lower_available=lo is not None, upper_available=hi is not None, near_p10=near_p10, pair_p90=pair_p90,
                rule=C.CONTRACT['length_schedule']['value'])


def half_octaves(selected, fitted=()):
    """Half-octave lengths around the selected length(s), inspected once (amendment §2.1): l / sqrt 2 and l sqrt 2, without
    those already fitted (compared to 1e-9 relative)."""
    have = [float(x) for x in fitted] + [float(x) for x in selected]
    out = []
    for l in selected:
        for x in (float(l) / math.sqrt(2.0), float(l) * math.sqrt(2.0)):
            if not any(abs(x - y) <= 1e-9 * y for y in have + out):
                out.append(x)
    return sorted(out)


def extend_octave(lengths, endpoint):
    """One octave extension at a supported endpoint ('lower' or 'upper'; amendment §2.1); a still-improving endpoint after it
    is an open search boundary, labelled by the caller."""
    ls = sorted(float(x) for x in lengths)
    return ls[0] / 2.0 if endpoint == 'lower' else ls[-1] * 2.0


def lambda_f_grid(P_known):
    """Geographic ridge search range (amendment §2.1): "the powers of ten from 10^(floor(log10(1/P_known))-1) through 10,
    plus the old grid values, deduplicated", P_known the supported known-coordinate captures of the fitting population.
    floor(log10(1/P)) = -ceil(log10 P) is taken on the integer P (no floating logarithm). A search range, not a prior;
    the raw lambda_f is never rescaled by landmarks, windows or output rank."""
    P = int(P_known)
    if P < 1:
        raise ValueError('P_known must be a positive capture count')
    ceil_log = 0 if P == 1 else len(str(P - 1))                  # smallest k with 10^k >= P
    exps = set(range(-ceil_log - 1, 2))
    vals = {float(f'1e{e}') for e in exps} | {float(v) for v in LAMBDA_F_OLD}
    return sorted(vals)


# ============================================================================================================ lattice
def encode_keys(b):
    """int64 key of lattice indices b (..., 2), ordered lexicographically in (b_x, b_y)."""
    return (b[..., 0] + KEY_OFF) * (1 << KEY_SHIFT) + (b[..., 1] + KEY_OFF)


def decode_keys(key):
    lo = (1 << KEY_SHIFT) - 1
    return torch.stack([(key >> KEY_SHIFT) - KEY_OFF, (key & lo) - KEY_OFF], -1) if isinstance(key, torch.Tensor) \
        else np.stack([(key >> KEY_SHIFT) - KEY_OFF, (key & lo) - KEY_OFF], -1)


def window_weights(coords, L, origin=(0.0, 0.0)):
    """The four windows of each coordinate (amendment §2.2): lattice index j = floor((s - origin)/L), the corner windows
    b = j + (0,0), (0,1), (1,0), (1,1), h_b = prod_j max(1 - |s_j/L - b_j|, 0) and v_b = h_b / sqrt(sum_a h_a^2), so
    sum_b v_b^2 = 1 (a corner with h_b = 0, a coordinate on a lattice line, is inactive). coords (N, 2) finite float64.
    Returns (b (N, 4, 2) int64, h (N, 4), v (N, 4))."""
    c = coords.to(F64)
    o = torch.as_tensor(origin, dtype=F64, device=c.device)
    u = (c - o) / float(L)
    j = torch.floor(u)
    t = u - j
    hx = torch.stack([1.0 - t[:, 0], t[:, 0]], 1)
    hy = torch.stack([1.0 - t[:, 1], t[:, 1]], 1)
    h = torch.stack([hx[:, dx] * hy[:, dy] for dx, dy in CORNERS], 1)
    v = h / torch.sqrt((h * h).sum(1, keepdim=True))
    b = j.to(torch.int64)[:, None, :] + torch.tensor(CORNERS, dtype=torch.int64, device=c.device)[None]
    return b, h, v


def localized_kernel(s, t, length, factor=FACTOR, origin=(0.0, 0.0)):
    """Exact localized kernel k_l(s, t) sum_b v_b(s) v_b(t) between paired rows of s and t (amendment §2.2), before any
    landmark approximation; unit diagonal."""
    L = float(factor) * float(length)
    bs, _, vs = window_weights(s, L, origin)
    bt, _, vt = window_weights(t, L, origin)
    same = (encode_keys(bs)[:, :, None] == encode_keys(bt)[:, None, :]).to(F64)
    w = (vs[:, :, None] * vt[:, None, :] * same).sum((1, 2))
    return G.matern32(torch.sqrt(((s.to(F64) - t.to(F64)) ** 2).sum(1)), length) * w


def probe_phases(n=None):
    """Deterministic uniform phases in a lattice cell (store.stream; purpose PROBE_PURPOSE): x from counters 0..n-1, y from
    n..2n-1."""
    n = int(PROBE['phases'] if n is None else n)
    u = stream(PROBE_PURPOSE, np.arange(2 * n, dtype=np.uint64)).astype(np.float64) / 2.0 ** 64
    return np.stack([u[:n], u[n:]], 1)


def localization_probe(factor=FACTOR, phases=None, half_cell_shift=False):
    """Localization check (amendment §2.3): on 4,096 uniform phases in a lattice cell, displacement lengths .125 ... 8
    times l and 16 equally spaced directions, the exact localized kernel k_l(s, t) sum_b v_b(s) v_b(t) against k_l(s, t);
    the maximum absolute error, in unit-kernel-variance units, must be <= .01. The check is free of l (lattice units:
    a displacement of d lengths is d / factor cells). half_cell_shift moves the lattice origin by half a cell (the
    option for the decisive model). Returns max_abs, the maxima per displacement, ok and the settings."""
    ph = torch.as_tensor(probe_phases() if phases is None else phases, dtype=F64)
    origin = (0.5, 0.5) if half_cell_shift else (0.0, 0.0)
    per = {}
    for d in PROBE['displacements']:
        worst = 0.0
        for a in range(int(PROBE['directions'])):
            ang = 2.0 * math.pi * a / int(PROBE['directions'])
            t = ph + (float(d) / float(factor)) * torch.tensor([math.cos(ang), math.sin(ang)], dtype=F64)
            # unit lattice (L = 1): length = 1 / factor
            err = (G.matern32(torch.full((len(ph),), float(d), dtype=F64), 1.0)
                   - localized_kernel(ph, t, 1.0 / float(factor), factor, origin)).abs().max()
            worst = max(worst, float(err))
        per[str(d)] = worst
    mx = max(per.values())
    return dict(factor=int(factor), max_abs=mx, per_displacement=per, ok=bool(mx <= float(PROBE['max_abs'])),
                tolerance=float(PROBE['max_abs']), phases=int(len(ph)), directions=int(PROBE['directions']),
                half_cell_shift=bool(half_cell_shift), purpose=PROBE_PURPOSE)


def lattice_factor(start=FACTOR, max_doublings=4, phases=None):
    """The lattice factor that passes the localization probe: start at L = 16 l and double L on failure (amendment §2.3
    "If the localization check fails, double L and repeat"). Returns (factor, the probe records)."""
    recs, f = [], int(start)
    for _ in range(int(max_doublings) + 1):
        recs.append(localization_probe(f, phases))
        if recs[-1]['ok']:
            return f, recs
        f *= 2
    raise RuntimeError(f'localization probe still fails at L = {f // 2} l: {recs[-1]["max_abs"]:.4f}')


# ============================================================================================================ coordinates
def unique_coordinates(xy):
    """Candidate landmark coordinates: the unique finite fit coordinates at millimetre rounding (lexicographic order, so
    the row index is the lexicographic rank used for ties) and their coordinate hashes H('landmark-pool', "E|N")."""
    xy = np.asarray(xy, np.float64)
    xy = xy[np.isfinite(xy).all(1)]
    cu = np.unique(np.round(xy, COORD_DECIMALS), axis=0)
    hh = hkeys(POOL_PURPOSE, [f'{a:.{COORD_DECIMALS}f}|{b:.{COORD_DECIMALS}f}' for a, b in cu])
    return cu, hh


def audit_panel(capture_keys, purpose, n=AUDIT):
    """Hash-drawn coordinate audit panel (amendment §2.3): positions of the up to n captures with the smallest
    H(purpose, capture_key). A bounded numerical audit, not the population of any loss."""
    h = hkeys(purpose, list(capture_keys))
    return np.sort(np.argsort(h, kind='stable')[:int(n)])


# ============================================================================================================ builder
def _ragged(off, wins):
    """Concatenated element indices of the ragged rows `wins` (rows w occupy off[w]:off[w+1])."""
    k = off[wins + 1] - off[wins]
    start = np.repeat(off[wins], k)
    local = np.arange(int(k.sum()), dtype=np.int64) - np.repeat(np.cumsum(k) - k, k)
    return start + local


def _fpt_group(X, lex, pre, k1):
    """Farthest-point traversal continued in a group of windows with equal pool size: X (Wg, p, 2) candidate coordinates in
    hash order, lex (Wg, p) their lexicographic ranks, pre (Wg, k0) positions already selected (k0 = 0: the traversal
    starts at position 0, the smallest coordinate hash). Each pick is the candidate farthest from the selected ones, ties
    to the lexicographically smallest coordinate. Returns positions (Wg, k1)."""
    Wg, p, _ = X.shape
    ar = torch.arange(Wg, device=X.device)
    sel = torch.empty(Wg, k1, dtype=torch.int64, device=X.device)
    mind = torch.full((Wg, p), float('inf'), dtype=F64, device=X.device)
    dist = lambda pick: torch.sqrt(((X - X[ar, pick][:, None, :]) ** 2).sum(-1))
    k0 = pre.shape[1]
    if k0 == 0:
        sel[:, 0] = 0
        mind = dist(sel[:, 0])
        k0 = 1
    else:
        sel[:, :k0] = pre
        for j in range(k0):
            mind = torch.minimum(mind, dist(pre[:, j]))
    big = torch.iinfo(torch.int64).max
    for j in range(k0, k1):
        mmax = mind.max(1, keepdim=True).values
        pick = torch.where(mind >= mmax, lex, torch.full_like(lex, big)).argmin(1)
        sel[:, j] = pick
        mind = torch.minimum(mind, dist(pick))
    return sel


class LocalBuilder:
    """Landmark hierarchies of the local windows of one length (amendment §2.2): for every lattice window with fit
    coordinates (h_b > 0), the candidate list (its unique fit coordinates ordered by coordinate hash), the pool (the
    first `pool` of them, doubled when needed) and the farthest-point landmarks (`landmarks` to start, or all if fewer).
    grow() doubles the landmarks of chosen windows (and their pools once exhausted); head() returns the features."""

    def __init__(self, coords_fit, length, factor=FACTOR, landmarks=LANDMARKS, pool=POOL, origin=(0.0, 0.0),
                 jitter=JITTER, device='cpu', unique=None):
        self.length, self.factor, self.jitter = float(length), int(factor), float(jitter)
        self.L = self.factor * self.length
        self.origin = (float(origin[0]), float(origin[1]))
        self.device = torch.device(device)
        self.landmarks0, self.pool0 = int(landmarks), int(pool)
        self.cu, self.hh = unique if unique is not None else unique_coordinates(coords_fit)
        cu = self.cu
        if len(cu) == 0:
            raise ValueError('no finite fit coordinate: a geographic head cannot be built')
        u = (cu - np.asarray(self.origin)) / self.L
        j = np.floor(u)
        t = u - j
        j = j.astype(np.int64)
        keys, cid = [], []
        ids = np.arange(len(cu), dtype=np.int64)
        for dx, dy in CORNERS:
            hx = t[:, 0] if dx else 1.0 - t[:, 0]
            hy = t[:, 1] if dy else 1.0 - t[:, 1]
            on = (hx * hy) > 0
            keys.append((j[on, 0] + dx + KEY_OFF) * (1 << KEY_SHIFT) + (j[on, 1] + dy + KEY_OFF))
            cid.append(ids[on])
        keys, cid = np.concatenate(keys), np.concatenate(cid)
        order = np.lexsort((self.hh[cid], keys))                     # by window, then by coordinate hash
        keys, self.cand = keys[order], cid[order]
        self.keys, first, cnt = np.unique(keys, return_index=True, return_counts=True)
        self.ptr = np.concatenate([first, [len(keys)]]).astype(np.int64)
        self.n_coords = cnt.astype(np.int64)
        W = len(self.keys)
        self.pool = np.minimum(self.pool0, self.n_coords)
        self.k = np.zeros(W, np.int64)
        self.off = np.zeros(W + 1, np.int64)
        self.pos = np.zeros(0, np.int64)                              # ragged landmark positions in the candidate lists
        self._traverse(np.arange(W, dtype=np.int64), np.minimum(self.landmarks0, self.pool))

    @property
    def n_windows(self):
        return int(len(self.keys))

    def _traverse(self, wins, k1):
        """Extend the landmark lists of windows `wins` to k1 landmarks each (within their current pools)."""
        k0 = self.k[wins]
        new_k = self.k.copy()
        new_k[wins] = k1
        new_off = np.concatenate([[0], np.cumsum(new_k)]).astype(np.int64)
        new_pos = np.empty(int(new_off[-1]), np.int64)
        keep = np.ones(len(self.k), bool)
        keep[wins] = False
        kw = np.flatnonzero(keep)
        if len(kw):
            new_pos[_ragged(new_off, kw)] = self.pos[_ragged(self.off, kw)]
        cu = torch.as_tensor(self.cu, device=self.device)
        group = np.stack([self.pool[wins], k0, k1], 1)
        for (p, a, b) in np.unique(group, axis=0):
            g = wins[(group == (p, a, b)).all(1)]
            step = max(1, (CHUNK // 4) // int(p))
            for s in range(0, len(g), step):
                gg = g[s:s + step]
                cidx = self.cand[self.ptr[gg][:, None] + np.arange(int(p))[None, :]]       # (Wg, p) coordinate ids
                X = cu[torch.as_tensor(cidx, device=self.device)]
                pre = torch.as_tensor(self.pos[_ragged(self.off, gg)].reshape(len(gg), int(a)), device=self.device)
                sel = _fpt_group(X, torch.as_tensor(cidx, device=self.device), pre, int(b))
                new_pos[_ragged(new_off, gg)] = sel.cpu().numpy().reshape(-1)
        self.k, self.off, self.pos = new_k, new_off, new_pos

    def exhausted(self):
        """Windows whose landmarks are all their unique fit coordinates (nothing left to add)."""
        return self.k >= self.n_coords

    def grow(self, wins):
        """Double the landmarks of the windows `wins` (amendment §2.3: "Double landmarks in deficient windows, then pools
        if exhausted"): k -> min(2k, unique coordinates); a pool the landmarks have exhausted is doubled (to at most all
        unique coordinates) until it holds the new count. Returns the windows that grew."""
        wins = np.asarray(wins, np.int64)
        wins = wins[self.k[wins] < self.n_coords[wins]]
        if not len(wins):
            return wins
        k1 = np.minimum(2 * self.k[wins], self.n_coords[wins])
        pool = self.pool[wins].copy()
        while True:
            short = pool < k1
            if not short.any():
                break
            pool[short] = np.minimum(2 * pool[short], self.n_coords[wins][short])
        self.pool[wins] = pool
        self._traverse(wins, k1)
        return wins

    def head(self):
        """The window features at the current hierarchies (uncentred)."""
        lm = self.cand[np.repeat(self.ptr[:-1], self.k) + self.pos]
        return LocalHead(length=self.length, factor=self.factor, origin=self.origin, jitter=self.jitter, keys=self.keys,
                         off=self.off, Z=self.cu[lm], lm=lm, n_coords=self.n_coords, pool=self.pool, device=self.device,
                         meta=dict(landmarks_start=self.landmarks0, pool_start=self.pool0, unique_coordinates=int(len(self.cu)),
                                   coord_decimals=COORD_DECIMALS, pool_purpose=POOL_PURPOSE))


# ============================================================================================================ features
class LocalHead:
    """Local Nyström window features of one length (amendment §2.2). Windows are sorted by lattice key; window w owns the
    features off[w]:off[w+1] (its landmarks Z in traversal order). R_b (lower Cholesky of k_l(Z_b, Z_b) + jitter I) are
    held per window size. A head is centred once (fit_centring returns a centred copy) and is then immutable."""
    kind = 'local_nystrom_windows'

    def __init__(self, length, factor, origin, jitter, keys, off, Z, lm, n_coords, pool, device='cpu', center_raw=None,
                 centring_weight=None, meta=None, factors=None):
        dev = torch.device(device)
        self.length, self.factor, self.jitter = float(length), int(factor), float(jitter)
        self.L = self.factor * self.length
        self.origin = (float(origin[0]), float(origin[1]))
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a).to(dev, dt)
        self.keys, self.off = t(keys, torch.int64), t(off, torch.int64)
        self.Z, self.lm = t(Z, F64), t(lm, torch.int64)
        self.n_coords, self.pool = t(n_coords, torch.int64), t(pool, torch.int64)
        self.ksize = self.off[1:] - self.off[:-1]
        self.m = int(self.off[-1])
        self.meta = dict(meta or {})
        self.center_raw = None if center_raw is None else t(center_raw, F64)
        self.centring_weight = centring_weight
        self.buckets = {}
        self.slot = torch.zeros(len(self.keys), dtype=torch.int64, device=dev)
        for k in torch.unique(self.ksize).tolist():
            wid = (self.ksize == k).nonzero().flatten()
            self.slot[wid] = torch.arange(len(wid), device=dev)
            if factors is not None:
                self.buckets[k] = (wid, factors[k].to(dev, F64))
                continue
            R = torch.empty(len(wid), k, k, dtype=F64, device=dev)
            eye = self.jitter * torch.eye(k, dtype=F64, device=dev)
            step = max(1, CHUNK // (k * k))
            for a in range(0, len(wid), step):
                Zb = self.Z[self.off[wid[a:a + step]][:, None] + torch.arange(k, device=dev)]
                Kb = G.matern32(torch.sqrt(((Zb[:, :, None, :] - Zb[:, None, :, :]) ** 2).sum(-1)), self.length)
                R[a:a + step] = torch.linalg.cholesky(Kb + eye)
            self.buckets[k] = (wid, R)

    # ---------------------------------------------------------------------------------------------------- bookkeeping
    @property
    def device(self):
        return self.Z.device

    @property
    def centred(self):
        return self.center_raw is not None

    @property
    def n_windows(self):
        return int(len(self.keys))

    def summary(self):
        ks = self.ksize
        return dict(kind=self.kind, length=self.length, factor=self.factor, L=self.L, origin=list(self.origin),
                    windows=self.n_windows, features=self.m, landmarks_max=int(ks.max()), landmarks_min=int(ks.min()),
                    windows_all_coordinates=int((ks >= self.n_coords).sum()), pool_max=int(self.pool.max()),
                    centred=self.centred, **self.meta)

    # ---------------------------------------------------------------------------------------------------- rows
    def pairs(self, coords):
        """Active (row, window) pairs of a batch: row (P,), window (P,), v_b (P,), with known (N,) (finite coordinates)
        and, per row, support = sum of v_b^2 over the active windows that exist (1 inside the training windows; less where
        the coordinate reaches a window without fit coordinates: support outside training) and the count of such missing
        windows."""
        c = coords.to(self.device, F64)
        N = c.shape[0]
        known = torch.isfinite(c).all(1)
        ki = known.nonzero().flatten()
        b, h, v = window_weights(c[ki], self.L, self.origin)
        key = encode_keys(b)
        w = torch.searchsorted(self.keys, key.reshape(-1)).reshape(key.shape)
        wc = w.clamp(max=max(self.n_windows - 1, 0))
        active = h > 0
        exists = active & (self.keys[wc] == key) if self.n_windows else torch.zeros_like(active)
        row = ki[:, None].expand(-1, 4)[exists]
        support = torch.zeros(N, dtype=F64, device=self.device).index_add_(0, row, (v[exists]) ** 2)
        missing = torch.zeros(N, dtype=torch.int64, device=self.device)
        missing[ki] = (active & ~exists).sum(1)
        return row, wc[exists], v[exists], known, support, missing

    def _kernel(self, c, row, win, v):
        """CSR pieces of the unwhitened rows v_b(s) k_l(s, Z_b): (crow, col, val)."""
        N = c.shape[0]
        kb = self.ksize[win]
        nnz = int(kb.sum())
        dev = self.device
        nzp = torch.repeat_interleave(torch.arange(len(win), device=dev), kb)
        col = self.off[win][nzp] + (torch.arange(nnz, device=dev) - (torch.cumsum(kb, 0) - kb)[nzp])
        d = torch.sqrt(((c[row[nzp]] - self.Z[col]) ** 2).sum(1))
        val = v[nzp] * G.matern32(d, self.length)
        crow = torch.zeros(N + 1, dtype=torch.int64, device=dev)
        crow[1:] = torch.cumsum(torch.zeros(N, dtype=torch.int64, device=dev).index_add_(0, row, kb), 0)
        return crow, col, val

    def rows(self, coords, centred=True):
        """geo.SparseRows of a batch in the kernel (unwhitened) domain: csr[i, off_b + j] = v_b(s_i) k_l(s_i, Z_b[j]) for
        the active windows of s_i, the implicit centring vector, and zero rows for missing coordinates. Use with
        to_beta / from_rows (module docstring)."""
        if centred and not self.centred:
            raise ValueError('the local head is not centred on the training stream (amendment §2.2): fit_centring first')
        c = coords.to(self.device, F64)
        row, win, v, known, _, _ = self.pairs(c)
        crow, col, val = self._kernel(c, row, win, v)
        csr = torch.sparse_csr_tensor(crow, col, val, size=(c.shape[0], self.m), check_invariants=False)
        return G.SparseRows(csr, self.center_raw if centred else None, known)

    # ---------------------------------------------------------------------------------------------------- whitening
    def _blocks(self, X, fn):
        out = torch.empty_like(X)
        K = X.shape[1]
        for k, (wid, R) in self.buckets.items():
            step = max(1, CHUNK // (k * max(K, k)))
            ar = torch.arange(k, device=self.device)
            for a in range(0, len(wid), step):
                idx = self.off[wid[a:a + step]][:, None] + ar
                out[idx] = fn(R[a:a + step], X[idx])
        return out

    def to_beta(self, U):
        """beta = blockdiag(R_b^-T) U (m, K): coefficients of the unwhitened kernel rows, evaluated once per product."""
        return self._blocks(U.to(self.device, F64), lambda R, X: torch.linalg.solve_triangular(R.transpose(1, 2), X, upper=True))

    def from_rows(self, Gm):
        """blockdiag(R_b^-1) G: the adjoint of to_beta (rows^T Y in the kernel domain -> Phi^T Y)."""
        return self._blocks(Gm.to(self.device, F64), lambda R, X: torch.linalg.solve_triangular(R, X, upper=False))

    def phi_dense(self, coords, centred=True):
        """Dense whitened feature rows (N, m): small problems and checks only."""
        r = self.rows(coords, centred)
        return self.from_rows(r.tmm(torch.eye(r.shape[0], dtype=F64, device=self.device))).T

    def f(self, coords, U):
        """f(s) = phi(s) U through the transformed coefficients (zero rows for missing coordinates)."""
        return self.rows(coords).mm(self.to_beta(U))

    # ---------------------------------------------------------------------------------------------------- centring
    def centring_sums(self, coords, weight):
        """(sum_i w_i v_b(s_i) k_l(s_i, Z_b) over known coordinates (m,), sum of their w_i)."""
        c = coords.to(self.device, F64)
        r = self.rows(c, centred=False)
        w = weight.to(self.device, F64) * r.known.to(F64)
        return torch.sparse.mm(r.csr.t(), w[:, None])[:, 0], w.sum()

    def with_centring(self, sum_k, sum_w):
        h = LocalHead.__new__(LocalHead)
        h.__dict__.update(self.__dict__)                    # landmarks and factors are shared, never modified
        h.center_raw = (sum_k / sum_w).to(self.device, F64)
        h.centring_weight = float(sum_w)
        return h

    def fit_centring(self, coords, weight, chunk=1 << 16):
        """A copy centred by the known-coordinate training capture/view mean of the raw features (amendment §2.2), from
        arrays of training coordinates and masses (chunked); this head is unchanged."""
        sk, sw = None, 0.0
        for a in range(0, coords.shape[0], int(chunk)):
            k, w = self.centring_sums(coords[a:a + chunk], weight[a:a + chunk])
            sk, sw = (k if sk is None else sk + k), sw + w
        return self.with_centring(sk, sw)

    def centring_record(self):
        c = None if self.center_raw is None else np.ascontiguousarray(self.center_raw.detach().cpu().numpy())
        return dict(kind=self.kind, m=self.m, length=self.length, centred=self.centred, weight_sum=self.centring_weight,
                    center_sha256=None if c is None else hashlib.sha256(c.tobytes()).hexdigest())

    # ---------------------------------------------------------------------------------------------------- omitted variance
    def omitted_variance(self, coords, detail=False):
        """d_l(s) = 1 - sum_b ||phi_b,raw(s)||^2 = 1 - sum_b v_b^2 k_l(s, Z_b)(K_b + jitter I)^-1 k_l(Z_b, s), before
        centring (amendment §2.3); NaN for missing coordinates; windows without fit coordinates contribute nothing, so d
        rises to 1 outside the training windows. With detail, also the per-pair values (row, window, v, d_b = 1 - rho_b),
        the support and the missing-window counts."""
        c = coords.to(self.device, F64)
        row, win, v, known, support, missing = self.pairs(c)
        rho = torch.zeros(len(win), dtype=F64, device=self.device)
        kb = self.ksize[win]
        for k, (wid, R) in self.buckets.items():
            sel = (kb == k).nonzero().flatten()
            if not len(sel):
                continue
            ar = torch.arange(k, device=self.device)
            if k <= GATHER_K:
                step = max(1, CHUNK // (k * k))
                for a in range(0, len(sel), step):
                    s_ = sel[a:a + step]
                    Zp = self.Z[self.off[win[s_]][:, None] + ar]
                    kern = G.matern32(torch.sqrt(((c[row[s_]][:, None, :] - Zp) ** 2).sum(-1)), self.length)
                    y = torch.linalg.solve_triangular(R[self.slot[win[s_]]], kern[..., None], upper=False)[..., 0]
                    rho[s_] = (y * y).sum(1)
            else:
                for w_ in torch.unique(win[sel]).tolist():
                    s_ = sel[win[sel] == w_]
                    Zb = self.Z[self.off[w_] + ar]
                    kern = G.matern32(G.dist(c[row[s_]], Zb), self.length)
                    y = torch.linalg.solve_triangular(R[self.slot[w_]], kern.T, upper=False)
                    rho[s_] = (y * y).sum(0)
        d = 1.0 - torch.zeros(c.shape[0], dtype=F64, device=self.device).index_add_(0, row, v * v * rho)
        d = torch.where(known, d, torch.full_like(d, float('nan')))
        if not detail:
            return d
        return d, dict(row=row, window=win, v=v, d_pair=1.0 - rho, support=support, missing_windows=missing, known=known)

    # ---------------------------------------------------------------------------------------------------- window blocks
    def gram_blocks(self, coords, weight, acc=None):
        """Accumulate the within-window blocks of sum_i w_i kappa_i kappa_i^T for the unwhitened rows kappa_i (per window
        size: (W_k, k, k)), with s = sum_i w_i kappa_i (m,) and the known mass: the statistics of the window-block
        preconditioner of the head solves (geo_heads). Nothing larger than the factors themselves is formed."""
        c = coords.to(self.device, F64)
        row, win, v, known, _, _ = self.pairs(c)
        w = weight.to(self.device, F64)
        if acc is None:
            acc = dict(K={k: torch.zeros_like(R) for k, (wid, R) in self.buckets.items()},
                       s=torch.zeros(self.m, dtype=F64, device=self.device), w=torch.zeros((), dtype=F64, device=self.device))
        crow, col, val = self._kernel(c, row, win, v)
        acc['w'] += (w * known.to(F64)).sum()
        kb = self.ksize[win]
        pstart = torch.cumsum(kb, 0) - kb
        nzp = torch.repeat_interleave(torch.arange(len(win), device=self.device), kb)
        acc['s'].index_add_(0, col, val * w[row][nzp])
        for k, (wid, R) in self.buckets.items():
            sel = (kb == k).nonzero().flatten()
            if not len(sel):
                continue
            ar = torch.arange(k, device=self.device)
            if k <= GATHER_K:
                step = max(1, CHUNK // (k * k))
                for a in range(0, len(sel), step):
                    s_ = sel[a:a + step]
                    kern = val[pstart[s_][:, None] + ar]
                    acc['K'][k].index_add_(0, self.slot[win[s_]], w[row[s_]][:, None, None] * kern[:, :, None] * kern[:, None, :])
            else:
                for w_ in torch.unique(win[sel]).tolist():
                    s_ = sel[win[sel] == w_]
                    kern = val[pstart[s_][:, None] + ar]
                    acc['K'][k][self.slot[w_]] += kern.T @ (w[row[s_]][:, None] * kern)
        return acc

    def precond(self, acc, lam):
        """Cholesky factors, per window, of G_b + lam I with G_b = sum_i w_i phi_b,i phi_b,i^T the whitened, centred
        within-window Gram (from gram_blocks): R_b^-1 [K_b - c_b s_b^T - s_b c_b^T + w c_b c_b^T] R_b^-T + lam I."""
        out = {}
        cr = self.center_raw if self.centred else torch.zeros(self.m, dtype=F64, device=self.device)
        for k, (wid, R) in self.buckets.items():
            idx = self.off[wid][:, None] + torch.arange(k, device=self.device)
            cb, sb = cr[idx], acc['s'][idx]
            Kc = acc['K'][k] - cb[:, :, None] * sb[:, None, :] - sb[:, :, None] * cb[:, None, :] \
                + acc['w'] * cb[:, :, None] * cb[:, None, :]
            X = torch.linalg.solve_triangular(R, Kc, upper=False)
            Gb = torch.linalg.solve_triangular(R, X.transpose(1, 2), upper=False)
            Gb = 0.5 * (Gb + Gb.transpose(1, 2)) + float(lam) * torch.eye(k, dtype=F64, device=self.device)
            out[k] = torch.linalg.cholesky(Gb)
        return out

    def precond_apply(self, factors, X):
        """blockdiag((G_b + lam I)^-1) X for a row-blocked X (m, K)."""
        out = torch.empty_like(X)
        K = X.shape[1]
        for k, (wid, R) in self.buckets.items():
            Lf = factors[k]
            step = max(1, CHUNK // (k * max(K, k)))
            ar = torch.arange(k, device=self.device)
            for a in range(0, len(wid), step):
                idx = self.off[wid[a:a + step]][:, None] + ar
                out[idx] = torch.cholesky_solve(X[idx], Lf[a:a + step])
        return out

    # ---------------------------------------------------------------------------------------------------- state
    def state_dict(self):
        """Plain tensors and numbers (a weights-only checkpoint accepts them): the whole head, factors included."""
        return dict(kind=self.kind, length=self.length, factor=self.factor, origin=list(self.origin), jitter=self.jitter,
                    keys=self.keys.cpu(), off=self.off.cpu(), Z=self.Z.cpu(), lm=self.lm.cpu(), n_coords=self.n_coords.cpu(),
                    pool=self.pool.cpu(), center_raw=None if self.center_raw is None else self.center_raw.cpu(),
                    centring_weight=self.centring_weight, meta=dict(self.meta),
                    factors={int(k): R.cpu() for k, (wid, R) in self.buckets.items()})

    @classmethod
    def from_state_dict(cls, sd, device=None):
        return cls(sd['length'], sd['factor'], sd['origin'], sd['jitter'], sd['keys'], sd['off'], sd['Z'], sd['lm'],
                   sd['n_coords'], sd['pool'], device or 'cpu', center_raw=sd['center_raw'],
                   centring_weight=sd['centring_weight'], meta=sd.get('meta'),
                   factors={int(k): v for k, v in sd['factors'].items()})

    # ---------------------------------------------------------------------------------------------------- shards
    def save(self, dirpath, shard_windows=1 << 18):
        """Write the head as window shards: shard_<i>.npz (keys, sizes, unique-coordinate counts, pools, landmarks,
        landmark ids, Cholesky factors of its windows flattened, centring slice) and manifest.json (settings, counts,
        sha256 of every shard). Returns the manifest."""
        from .store import atomic_json, atomic_npz, sha
        d = Path(dirpath)
        d.mkdir(parents=True, exist_ok=True)
        W = self.n_windows
        off = self.off.cpu().numpy()
        ks = self.ksize.cpu().numpy()
        roff = np.concatenate([[0], np.cumsum(ks * ks)]).astype(np.int64)
        Rflat = np.empty(int(roff[-1]))
        for k, (wid, R) in self.buckets.items():
            Rflat[roff[wid.cpu().numpy()][:, None] + np.arange(k * k)[None, :]] = R.reshape(len(wid), k * k).cpu().numpy()
        shards = []
        for i, a in enumerate(range(0, max(W, 1), int(shard_windows))):
            b = min(W, a + int(shard_windows))
            lo, hi = int(off[a]), int(off[b])
            Rf = Rflat[roff[a]:roff[b]]
            arrays = dict(keys=self.keys[a:b].cpu().numpy(), ksize=ks[a:b], n_coords=self.n_coords[a:b].cpu().numpy(),
                          pool=self.pool[a:b].cpu().numpy(), Z=self.Z[lo:hi].cpu().numpy(), lm=self.lm[lo:hi].cpu().numpy(),
                          R=Rf, center_raw=(self.center_raw[lo:hi].cpu().numpy() if self.centred else np.zeros(0)))
            p = d / f'shard_{i:05d}.npz'
            atomic_npz(p, **arrays)
            shards.append(dict(file=p.name, windows=[a, b], features=[lo, hi], sha256=sha(p), bytes=p.stat().st_size))
        man = dict(self.summary(), jitter=self.jitter, centring_weight=self.centring_weight, shards=shards,
                   shard_windows=int(shard_windows), layout='local_head_v1')
        atomic_json(d / 'manifest.json', man)
        return man

    @classmethod
    def load(cls, dirpath, device='cpu', verify=True):
        """A head from its window shards (the factors are read, not recomputed); verify re-hashes every shard."""
        from .store import sha
        d = Path(dirpath)
        man = json.loads((d / 'manifest.json').read_text())
        if man.get('layout') != 'local_head_v1':
            raise ValueError(f'{d}: not a local head (layout {man.get("layout")})')
        parts = []
        for s in man['shards']:
            if verify and sha(d / s['file']) != s['sha256']:
                raise ValueError(f'{d / s["file"]} differs from its manifest')
            with np.load(d / s['file']) as z:
                parts.append({k: z[k] for k in z.files})
        cat = lambda k: np.concatenate([p[k] for p in parts])
        ks = cat('ksize')
        off = np.concatenate([[0], np.cumsum(ks)]).astype(np.int64)
        Rf = cat('R')
        roff = np.concatenate([[0], np.cumsum(ks * ks)]).astype(np.int64)
        factors = {}
        for k in np.unique(ks).tolist():
            wid = np.flatnonzero(ks == k)
            factors[int(k)] = torch.as_tensor(Rf[roff[wid][:, None] + np.arange(k * k)[None, :]].reshape(len(wid), k, k))
        cr = cat('center_raw')
        meta = {k: man[k] for k in ('landmarks_start', 'pool_start', 'unique_coordinates', 'coord_decimals', 'pool_purpose')
                if k in man}
        return cls(man['length'], man['factor'], man['origin'], man['jitter'], cat('keys'), off, cat('Z'), cat('lm'),
                   cat('n_coords'), cat('pool'), device, center_raw=(cr if man['centred'] else None),
                   centring_weight=man.get('centring_weight'), meta=meta, factors=factors)


# ============================================================================================================ admission
def admission(d, weight, rule=None):
    """Numerical admission of an approximation on an audit panel (amendment §2.3): the weighted mean of the omitted
    variance must be <= .01 and at least 99 % of the mass must have d <= .05. Tiny negative roundoff (d >= -jitter) is
    recorded apart; a materially negative value (d < -jitter) fails the algebra check. Rows with NaN d (no coordinate)
    carry no weight here. Returns the achieved values and ok."""
    rule = OMITTED if rule is None else rule
    d = torch.as_tensor(d, dtype=F64)
    w = torch.as_tensor(weight, dtype=F64).to(d.device)
    ok = torch.isfinite(d)
    d, w = d[ok], w[ok]
    tot = float(w.sum())
    if tot <= 0:
        return dict(n=0, mass=0.0, mean=None, share_within=None, ok=False, reason='no audited mass')
    neg = d < 0
    material = bool((d < -NEGATIVE_TOL).any())
    mean = float((w * d).sum() / tot)
    share = float(w[d <= float(rule['d_max'])].sum() / tot)
    order = torch.argsort(d)
    cw = torch.cumsum(w[order], 0) / tot
    q = lambda p: float(d[order][min(len(d) - 1, int(torch.searchsorted(cw, torch.tensor(p, dtype=F64, device=cw.device))))])
    return dict(n=int(len(d)), mass=tot, mean=mean, share_within=share, d_max=float(rule['d_max']),
                mean_max=float(rule['mean_max']), mass_share=float(rule['mass_share']),
                ok=bool(mean <= float(rule['mean_max']) and share >= float(rule['mass_share']) and not material),
                negative_count=int(neg.sum()), negative_min=float(d.min()) if bool(neg.any()) else 0.0,
                materially_negative=material, max=float(d.max()), p50=q(0.5), p90=q(0.9), p99=q(0.99))


def deficient_windows(detail, weight, n_windows, rule=None):
    """Windows that do not attain the admission requirement on the audit pairs they hold (weights w_i v_b(s_i)^2): weighted
    mean of d_b above mean_max, or less than mass_share of their weight with d_b <= d_max; and, so that a failing panel
    always names a window, the worst window (largest d_b) of every audited coordinate whose own d exceeds d_max.
    Returns (window indices, per-window mean, per-window share)."""
    rule = OMITTED if rule is None else rule
    row, win, v, dp = detail['row'], detail['window'], detail['v'], detail['d_pair']
    w = torch.as_tensor(weight, dtype=F64).to(row.device)[row] * v * v
    z = lambda: torch.zeros(n_windows, dtype=F64, device=row.device)
    mass = z().index_add_(0, win, w)
    mean = z().index_add_(0, win, w * dp) / mass.clamp(min=1e-300)
    share = z().index_add_(0, win, w * (dp <= float(rule['d_max'])).to(F64)) / mass.clamp(min=1e-300)
    bad = (mass > 0) & ((mean > float(rule['mean_max'])) | (share < float(rule['mass_share'])))
    N = int(detail['known'].shape[0])
    d_row = torch.zeros(N, dtype=F64, device=row.device).index_add_(0, row, v * v * dp) + (1.0 - detail['support'])
    over = d_row[row] > float(rule['d_max'])
    if bool(over.any()):
        worst = torch.full((N,), -1.0, dtype=F64, device=row.device).scatter_reduce_(0, row, dp, reduce='amax')
        bad[win[over & (dp >= worst[row])]] = True
    return bad.nonzero().flatten(), mean, share


def refine(builder, audit_coords, audit_weight, max_rounds=64, max_features=None, log=None):
    """Admission loop of one length on the fit audit panel (amendment §2.3): measure d_l, and while the requirement is not
    met double the landmarks of the deficient windows (then their pools once exhausted). Stops when admitted; when no
    deficient window can grow ("training coordinates are all included": the jitter is the limiting error, reported, never
    filled with noise); or at a stated resource boundary (max_rounds, max_features). Returns (head, record with every
    round's achieved values)."""
    coords = torch.as_tensor(audit_coords, dtype=F64)
    w = torch.as_tensor(audit_weight, dtype=F64)
    rounds, status = [], None
    while True:
        head = builder.head()
        d, det = head.omitted_variance(coords, detail=True)
        adm = admission(d, w)
        rec = dict(round=len(rounds), features=head.m, windows=head.n_windows, landmarks_max=int(head.ksize.max()),
                   admission=adm)
        rounds.append(rec)
        if log is not None:
            log(rec)
        if adm['ok']:
            status = 'admitted'
            break
        if adm.get('materially_negative'):
            status = 'algebra check failed: materially negative omitted variance'
            break
        bad, _, _ = deficient_windows(det, w, head.n_windows)
        bad = bad.cpu().numpy()
        can = bad[~builder.exhausted()[bad]]
        rec.update(deficient=int(len(bad)), growable=int(len(can)))
        if not len(can):
            status = 'not admitted: every deficient window holds all its training coordinates (jitter-limited)'
            break
        if len(rounds) >= int(max_rounds):
            status = 'not admitted: round boundary reached (geographic approximation incomplete)'
            break
        if max_features is not None and head.m + int(builder.k[can].sum()) > int(max_features):
            status = 'not admitted: feature boundary reached (geographic approximation incomplete)'
            break
        builder.grow(can)
    return head, dict(length=builder.length, status=status, admitted=status == 'admitted', rounds=rounds,
                      final=rounds[-1]['admission'], windows_all_coordinates=int(builder.exhausted().sum()))


def tile10(coords):
    """Occupied 10-km metadata tile id of each coordinate (floor(E / 10 km), floor(N / 10 km)); -1 for missing."""
    c = np.asarray(coords, np.float64)
    ok = np.isfinite(c).all(1)
    out = np.full(len(c), -1, np.int64)
    t = np.floor(c[ok] / 10000.0).astype(np.int64)
    out[ok] = t[:, 0] * 100000 + t[:, 1]
    return out


def omitted_table(d, weight, strata):
    """Diagnostics of the omitted variance by stratum (amendment §2.3: "by source, support band and occupied 10-km metadata
    tiles; sparse strata stay visible"): for every stratum name -> codes array, one row per code with count, mass, weighted
    mean d, mass share within d_max and the maximum. Returns a list of dict rows (every code kept, however small)."""
    d = np.asarray(torch.as_tensor(d).cpu(), np.float64)
    w = np.asarray(torch.as_tensor(weight).cpu(), np.float64)
    ok = np.isfinite(d)
    rows = []
    for name, codes in strata.items():
        codes = np.asarray(codes)
        for c in np.unique(codes[ok]):
            s = ok & (codes == c)
            m = w[s].sum()
            rows.append(dict(stratum=name, code=(c.item() if hasattr(c, 'item') else c), n=int(s.sum()), mass=float(m),
                             mean=float((w[s] * d[s]).sum() / m) if m > 0 else None,
                             share_within=float(w[s][d[s] <= OMITTED['d_max']].sum() / m) if m > 0 else None,
                             max=float(d[s].max())))
    return rows


# ============================================================================================================ heads of a rule
def build_heads(rule, coords_fit, lengths, coords=None, weight=None, audit_coords=None, audit_weight=None, origin=None,
                device='cpu', max_rounds=64, max_features=None, log=None):
    """Local window heads of the registered representation (rule = geo.representation_rule(gen), kind
    'local_nystrom_windows'), one per length: lattice factor from the localization probe (start CONTRACT
    local_lattice_factor, doubled on failure), hierarchies from the unique fit coordinates (CONTRACT local_landmarks_start,
    local_pool), refinement to the omitted-variance admission on the fit audit panel when one is given, centring on the
    training coordinates and masses (coords, weight; required). origin: lattice origin per length as a function
    L -> (x, y), default (0, 0); the half-cell shift of the decisive check is lambda L: (L / 2, L / 2).
    Returns (list of centred LocalHead, receipt)."""
    if rule.get('kind') != 'local_nystrom_windows':
        raise NotImplementedError(f'representation {rule.get("kind")!r} is not local_nystrom_windows')
    if coords is None or weight is None:
        raise ValueError('build_heads needs the training coordinates and masses to centre the features (amendment §2.2)')
    factor, probes = lattice_factor()
    uniq = unique_coordinates(np.asarray(torch.as_tensor(coords_fit).cpu()))
    cw = torch.as_tensor(coords, dtype=F64, device=device)
    ww = torch.as_tensor(weight, dtype=F64, device=device)
    heads, recs = [], []
    for l in lengths:
        o = (0.0, 0.0) if origin is None else origin(factor * float(l))
        b = LocalBuilder(None, l, factor, LANDMARKS, POOL, o, JITTER, device, unique=uniq)
        if audit_coords is not None:
            head, rec = refine(b, audit_coords, audit_weight, max_rounds, max_features, log)
        else:
            head, rec = b.head(), dict(length=float(l), status='not audited', admitted=None, rounds=[])
        head = head.fit_centring(cw, ww)
        heads.append(head)
        recs.append(dict(rec, summary=head.summary(), centring=head.centring_record()))
    return heads, dict(kind='local_nystrom_windows', placeholder=bool(rule.get('placeholder')),
                       certified=bool(rule.get('certified')), factor=factor, localization=probes, heads=recs,
                       unique_coordinates=int(len(uniq[0])))

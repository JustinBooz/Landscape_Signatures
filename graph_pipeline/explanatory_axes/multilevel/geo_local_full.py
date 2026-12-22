"""Fine-length local window features (user rulings 2026-10-06 09:03, "Ok both then": D1 and D2; 2026-10-05 15:40:
geography at every length). New code beside geo_local.py and geographic.feature_for, which are unchanged.

D1: the landmark candidates of a window are EVERY unique fit coordinate of the window (pool = all of them) instead of the
    first 8,192 by coordinate hash. Everything else is geo_local's: the lattice (L = 16 l, origin (0, 0)), the unique fit
    coordinates at millimetre rounding, the farthest-point traversal from the smallest coordinate hash with lexicographic
    ties, 32 starting landmarks, doubling of deficient windows, Matern-3/2 kernel and jitter, admission thresholds
    (weighted mean d <= .01, mass share with d <= .05 >= .99) and the deficient-window rule. A window that holds at most
    8,192 unique coordinates therefore gets exactly geo_local.LocalBuilder's landmarks.
D2: refinement and admission are audited against the whole fit population (every known-coordinate fit capture, with its
    mass) instead of the 65,536-capture hash panel 'geo-fit-feature-audit'.
Lengths (construction()): above 8,192 m the registered construction of geographic.feature_for (its code path and its
identity, so stored features are reused and a rebuild gives identical features); 8,192 m down to 512 m D1; 256 m and finer
D1 + D2 (D2 is "needed at 256 m and finer"; applying D1 there too is this module's default and is recorded with every
build: windows with <= 8,192 coordinates are unaffected by it).

Memory. The omitted variance, refinement and centring are computed window by window in bounded blocks (BLOCK_ELEMS
float64 elements per temporary); a window's Cholesky factor is built when that window is evaluated, by the expression of
geo_local.LocalHead, and only the per-pair results are kept between refinement rounds (a window whose landmarks did not
change keeps its results: same landmarks, same values). The final features are a geo_local.LocalHead (the class geo_heads
consumes and verifies), whose factors are built once at the end, on the device chosen for them.
"""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import geo as G
from . import geo_local as GL

F64 = torch.float64
MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FULL_POOL = 1 << 60                # "every unique coordinate": LocalBuilder clips the pool to the window's coordinates
D1_ABOVE = 256.0                   # D1 alone for D1_ABOVE < l <= REGISTERED_ABOVE
REGISTERED_ABOVE = 8192.0          # the registered construction above this length
BLOCK_ELEMS = 1 << 25              # float64 elements per temporary block (256 MB; memory bound only)
POOL_TEXT = 'all unique fit coordinates of the window (D1)'


def construction(length, registered_above=REGISTERED_ABOVE, d1_above=D1_ABOVE):
    """'registered' (l > 8,192 m), 'D1' (256 m < l <= 8,192 m) or 'D1+D2' (l <= 256 m)."""
    l = float(length)
    if l > float(registered_above):
        return 'registered'
    return 'D1' if l > float(d1_above) else 'D1+D2'


# ============================================================================================================ D1 builder
def _fpt_masked(X, lex, valid, pre, k1):
    """geo_local._fpt_group on windows of different pool sizes padded to a common width: padded candidates carry minimum
    distance -inf (never the farthest, never picked) and the largest id (never a tie winner); valid picks, ties and the
    start (position 0, the smallest coordinate hash) are those of _fpt_group."""
    Wg, p, _ = X.shape
    ar = torch.arange(Wg, device=X.device)
    sel = torch.empty(Wg, k1, dtype=torch.int64, device=X.device)
    dist = lambda pick: torch.sqrt(((X - X[ar, pick][:, None, :]) ** 2).sum(-1))
    k0 = pre.shape[1]
    if k0 == 0:
        sel[:, 0] = 0
        mind = dist(sel[:, 0])
        k0 = 1
    else:
        mind = torch.full((Wg, p), float('inf'), dtype=F64, device=X.device)
        sel[:, :k0] = pre
        for j in range(k0):
            mind = torch.minimum(mind, dist(pre[:, j]))
    mind = torch.where(valid, mind, torch.full_like(mind, float('-inf')))
    big = torch.iinfo(torch.int64).max
    for j in range(k0, k1):
        mmax = mind.max(1, keepdim=True).values
        pick = torch.where(mind >= mmax, lex, torch.full_like(lex, big)).argmin(1)
        sel[:, j] = pick
        mind = torch.minimum(mind, dist(pick))
    return sel


class FullPoolBuilder(GL.LocalBuilder):
    """geo_local.LocalBuilder with D1: every window's pool is all its unique fit coordinates from the start (grow() then only
    doubles landmarks). `batched` traverses windows of different pool sizes together (same picks as the production
    grouping by exact pool size, which is launch-bound on a GPU with many windows; tested equal); default on CUDA."""

    def __init__(self, coords_fit, length, factor=GL.FACTOR, landmarks=GL.LANDMARKS, origin=(0.0, 0.0), jitter=GL.JITTER,
                 device='cpu', unique=None, batched=None):
        self.batched = (torch.device(device).type == 'cuda') if batched is None else bool(batched)
        super().__init__(coords_fit, length, factor, landmarks, FULL_POOL, origin, jitter, device, unique)

    def _traverse(self, wins, k1):
        if not self.batched:
            return super()._traverse(wins, k1)
        wins = np.asarray(wins, np.int64)
        k1 = np.broadcast_to(np.asarray(k1, np.int64), wins.shape).copy()
        k0 = self.k[wins]
        new_k = self.k.copy()
        new_k[wins] = k1
        new_off = np.concatenate([[0], np.cumsum(new_k)]).astype(np.int64)
        new_pos = np.empty(int(new_off[-1]), np.int64)
        keep = np.ones(len(self.k), bool)
        keep[wins] = False
        kw = np.flatnonzero(keep)
        if len(kw):
            new_pos[GL._ragged(new_off, kw)] = self.pos[GL._ragged(self.off, kw)]
        cu = torch.as_tensor(self.cu, device=self.device)
        bucket = np.ceil(np.log2(np.maximum(self.pool[wins], 1))).astype(np.int64)
        ug, inv = np.unique(np.stack([bucket, k0, k1], 1), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for gi, (_, a, b) in enumerate(ug):
            g = wins[inv == gi]
            pg = self.pool[g]
            order = np.argsort(-pg, kind='stable')
            g, pg = g[order], pg[order]
            i = 0
            while i < len(g):
                pmax = int(pg[i])
                step = max(1, (GL.CHUNK // 4) // pmax)
                gg, pp = g[i:i + step], pg[i:i + step]
                i += step
                ar = np.arange(pmax)[None, :]
                valid = ar < pp[:, None]
                cidx = np.where(valid, self.cand[np.minimum(self.ptr[gg][:, None] + ar, len(self.cand) - 1)], 0)
                X = cu[torch.as_tensor(cidx, device=self.device)]
                lex = torch.as_tensor(np.where(valid, cidx, np.iinfo(np.int64).max), device=self.device)
                pre = torch.as_tensor(self.pos[GL._ragged(self.off, gg)].reshape(len(gg), int(a)), device=self.device)
                sel = _fpt_masked(X, lex, torch.as_tensor(valid, device=self.device), pre, int(b))
                new_pos[GL._ragged(new_off, gg)] = sel.cpu().numpy().reshape(-1)
        self.k, self.off, self.pos = new_k, new_off, new_pos

    def head(self, device=None):
        return head_of(self, device)                   # meta: only the keys LocalHead.load restores (identity-stable)


def head_of(builder, device=None):
    """builder.head() (geo_local.LocalBuilder.head: the window features at the current hierarchies, uncentred) built on
    `device` (default the builder's)."""
    b = builder
    lm = b.cand[np.repeat(b.ptr[:-1], b.k) + b.pos]
    pool0 = b.pool0 if b.pool0 < FULL_POOL else POOL_TEXT
    return GL.LocalHead(length=b.length, factor=b.factor, origin=b.origin, jitter=b.jitter, keys=b.keys, off=b.off,
                        Z=b.cu[lm], lm=lm, n_coords=b.n_coords, pool=b.pool, device=device or b.device,
                        meta=dict(landmarks_start=b.landmarks0, pool_start=pool0, unique_coordinates=int(len(b.cu)),
                                  coord_decimals=GL.COORD_DECIMALS, pool_purpose=GL.POOL_PURPOSE))


# ============================================================================================================ window views
class _Windows:
    """Window keys, landmark offsets, landmark coordinates and (optionally) the factors of a builder or a LocalHead, on one
    device, without building the factors of a builder."""

    def __init__(self, src, device):
        dev = torch.device(device)
        self.dev = dev
        self.length, self.jitter, self.L, self.origin = float(src.length), float(src.jitter), float(src.L), src.origin
        if isinstance(src, GL.LocalHead):
            self.head = src
            self.keys = src.keys.to(dev)
            self.off = src.off.cpu().numpy()
            self.Z = src.Z.to(dev)
            self.k = (src.off[1:] - src.off[:-1]).cpu().numpy()
        else:
            self.head = None
            lm = src.cand[np.repeat(src.ptr[:-1], src.k) + src.pos]
            self.keys = torch.as_tensor(src.keys, device=dev)
            self.off = np.asarray(src.off, np.int64)
            self.Z = torch.as_tensor(src.cu[lm], dtype=F64, device=dev)
            self.k = np.asarray(src.k, np.int64)
        self.W = int(len(self.k))

    def Zw(self, w):
        return self.Z[int(self.off[w]):int(self.off[w + 1])]

    def factor(self, w):
        """R_w, lower Cholesky of k_l(Z_w, Z_w) + jitter I, by LocalHead's expression (the head's own factor when the source
        is a head)."""
        if self.head is not None:
            k = int(self.k[w])
            wid, R = self.head.buckets[k]
            return R[int(self.head.slot[w])].to(self.dev)
        return window_factors(self.Zw(w)[None], self.length, self.jitter)[0]

    def factors(self, ws):
        """Factors of windows `ws` of one size, batched as LocalHead builds them."""
        if self.head is not None:
            return torch.stack([self.factor(int(w)) for w in ws])
        k = int(self.k[ws[0]])
        Zb = torch.stack([self.Zw(int(w)) for w in ws]) if k else None
        return window_factors(Zb, self.length, self.jitter)


def window_factors(Zb, length, jitter):
    """LocalHead's factor expression for a batch (n, k, 2) of landmark sets, in steps of geo_local.CHUNK elements."""
    n, k, _ = Zb.shape
    R = torch.empty(n, k, k, dtype=F64, device=Zb.device)
    eye = float(jitter) * torch.eye(k, dtype=F64, device=Zb.device)
    step = max(1, GL.CHUNK // (k * k))
    for a in range(0, n, step):
        Z = Zb[a:a + step]
        Kb = G.matern32(torch.sqrt(((Z[:, :, None, :] - Z[:, None, :, :]) ** 2).sum(-1)), length)
        R[a:a + step] = torch.linalg.cholesky(Kb + eye)
    return R


def pairs(keys, L, origin, coords):
    """geo_local.LocalHead.pairs for sorted window keys: active (row, window) pairs that exist, v_b, known, support and
    missing-window counts."""
    c = coords.to(keys.device, F64)
    N = c.shape[0]
    W = int(keys.shape[0])
    known = torch.isfinite(c).all(1)
    ki = known.nonzero().flatten()
    b, h, v = GL.window_weights(c[ki], L, origin)
    key = GL.encode_keys(b)
    w = torch.searchsorted(keys, key.reshape(-1)).reshape(key.shape)
    wc = w.clamp(max=max(W - 1, 0))
    active = h > 0
    exists = active & (keys[wc] == key) if W else torch.zeros_like(active)
    row = ki[:, None].expand(-1, 4)[exists]
    support = torch.zeros(N, dtype=F64, device=c.device).index_add_(0, row, (v[exists]) ** 2)
    missing = torch.zeros(N, dtype=torch.int64, device=c.device)
    missing[ki] = (active & ~exists).sum(1)
    return row, wc[exists], v[exists], known, support, missing


# ============================================================================================================ omitted variance
class OmittedVariance:
    """Per-pair omitted local variance d_b = 1 - k_l(s, Z_b) (K_b + jitter I)^-1 k_l(Z_b, s) of a fixed set of audit
    coordinates, computed window by window (geo_local.LocalHead.omitted_variance with detail, memory-bounded). Windows of
    at most geo_local.GATHER_K landmarks are solved per pair in gathered batches and larger windows by one triangular solve
    per block of pairs, as LocalHead does. Per-window results are kept with the window's landmark count: a later call on a
    source whose window has the same count (the same landmarks: traversal prefixes) reuses them."""

    def __init__(self, keys_src, coords, device='cpu', block_elems=BLOCK_ELEMS):
        dev = torch.device(device)
        self.dev, self.block = dev, int(block_elems)
        self.c = torch.as_tensor(coords, dtype=F64).to(dev)
        keys = (keys_src.keys if isinstance(keys_src.keys, torch.Tensor) else torch.as_tensor(keys_src.keys)).to(dev)
        self.row, self.win, self.v, self.known, self.support, self.missing = pairs(keys, float(keys_src.L),
                                                                                 keys_src.origin, self.c)
        self.W = int(keys.shape[0])
        win = self.win.cpu().numpy()
        o = np.argsort(win, kind='stable')
        ws = win[o]
        self.windows = np.unique(ws)
        a = np.searchsorted(ws, self.windows)
        e = np.searchsorted(ws, self.windows, side='right')
        self._pairs = {int(w): torch.as_tensor(o[x:y], device=dev) for w, x, y in zip(self.windows, a, e)}
        self._rho = {}                                   # window -> (landmark count, rho of its pairs)

    def __call__(self, src):
        wv = _Windows(src, self.dev)
        rho = torch.zeros(len(self.win), dtype=F64, device=self.dev)
        todo = [int(w) for w in self.windows if self._rho.get(int(w), (None,))[0] != int(wv.k[w])]
        small = [w for w in todo if int(wv.k[w]) <= GL.GATHER_K]
        large = [w for w in todo if int(wv.k[w]) > GL.GATHER_K]
        for k in sorted({int(wv.k[w]) for w in small}):
            ws = np.asarray([w for w in small if int(wv.k[w]) == k], np.int64)
            R = wv.factors(ws)
            slot = torch.full((wv.W,), -1, dtype=torch.int64, device=self.dev)
            slot[torch.as_tensor(ws, device=self.dev)] = torch.arange(len(ws), device=self.dev)
            sel = torch.cat([self._pairs[int(w)] for w in ws])
            sel = sel.sort().values                     # pair order, as LocalHead
            ar = torch.arange(k, device=self.dev)
            step = max(1, GL.CHUNK // (k * k))
            offs = torch.as_tensor(wv.off, device=self.dev)
            for a in range(0, len(sel), step):
                s_ = sel[a:a + step]
                Zp = wv.Z[offs[self.win[s_]][:, None] + ar]
                kern = G.matern32(torch.sqrt(((self.c[self.row[s_]][:, None, :] - Zp) ** 2).sum(-1)), wv.length)
                y = torch.linalg.solve_triangular(R[slot[self.win[s_]]], kern[..., None], upper=False)[..., 0]
                rho[s_] = (y * y).sum(1)
            for w in ws:
                self._rho[int(w)] = (k, rho[self._pairs[int(w)]].clone())
        for w in large:
            k = int(wv.k[w])
            R = wv.factor(w)
            Zb = wv.Zw(w)
            s_all = self._pairs[w]
            step = max(1, self.block // k)
            for a in range(0, len(s_all), step):
                s_ = s_all[a:a + step]
                kern = G.matern32(G.dist(self.c[self.row[s_]], Zb), wv.length)
                y = torch.linalg.solve_triangular(R, kern.T, upper=False)
                rho[s_] = (y * y).sum(0)
            self._rho[w] = (k, rho[s_all].clone())
        for w in self.windows:
            if int(w) not in todo:
                rho[self._pairs[int(w)]] = self._rho[int(w)][1]
        d = 1.0 - torch.zeros(self.c.shape[0], dtype=F64, device=self.dev).index_add_(0, self.row, self.v * self.v * rho)
        d = torch.where(self.known, d, torch.full_like(d, float('nan')))
        return d, dict(row=self.row, window=self.win, v=self.v, d_pair=1.0 - rho, support=self.support,
                       missing_windows=self.missing, known=self.known, recomputed_windows=len(todo))


def omitted_variance(src, coords, detail=False, device=None, block_elems=BLOCK_ELEMS):
    """d_l(s) of a builder or LocalHead, window by window (LocalHead.omitted_variance, memory-bounded)."""
    dev = device or src.device
    d, det = OmittedVariance(src, coords, dev, block_elems)(src)
    return (d, det) if detail else d


def refine(builder, audit_coords, audit_weight, max_rounds=64, max_features=None, log=None, device=None,
           block_elems=BLOCK_ELEMS):
    """geo_local.refine with the omitted variance computed window by window (OmittedVariance): the same rounds, records,
    admission (geo_local.admission), deficient windows (geo_local.deficient_windows), growth (builder.grow) and stopping
    statuses; no LocalHead (and no factor set) is built during the rounds. Returns the record of geo_local.refine (the
    caller builds the final head from the builder)."""
    dev = torch.device(device or builder.device)
    w = torch.as_tensor(audit_weight, dtype=F64).to(dev)
    ov = OmittedVariance(builder, audit_coords, dev, block_elems)
    rounds, status = [], None
    while True:
        t = time.time()
        d, det = ov(builder)
        adm = GL.admission(d, w)
        rec = dict(round=len(rounds), features=int(builder.k.sum()), windows=builder.n_windows,
                   landmarks_max=int(builder.k.max()), admission=adm)
        rounds.append(rec)
        if log is not None:
            log(dict(rec, seconds=round(time.time() - t, 2), recomputed_windows=det['recomputed_windows']))
        if adm['ok']:
            status = 'admitted'
            break
        if adm.get('materially_negative'):
            status = 'algebra check failed: materially negative omitted variance'
            break
        bad, _, _ = GL.deficient_windows(det, w, builder.n_windows)
        bad = bad.cpu().numpy()
        can = bad[~builder.exhausted()[bad]]
        rec.update(deficient=int(len(bad)), growable=int(len(can)))
        if not len(can):
            status = 'not admitted: every deficient window holds all its training coordinates (jitter-limited)'
            break
        if len(rounds) >= int(max_rounds):
            status = 'not admitted: round boundary reached (geographic approximation incomplete)'
            break
        if max_features is not None and int(builder.k.sum()) + int(builder.k[can].sum()) > int(max_features):
            status = 'not admitted: feature boundary reached (geographic approximation incomplete)'
            break
        builder.grow(can)
    return dict(length=builder.length, status=status, admitted=status == 'admitted', rounds=rounds,
                final=rounds[-1]['admission'], windows_all_coordinates=int(builder.exhausted().sum()))


# ============================================================================================================ centring
def centring_sums(head, coords, weight, rows=1 << 16, block_elems=BLOCK_ELEMS):
    """(sum_i w_i v_b(s_i) k_l(s_i, Z_b) over known coordinates (m,), sum of their w_i): LocalHead.centring_sums over all
    rows, window by window in bounded blocks (no CSR of the whole batch)."""
    dev = head.device
    sk = torch.zeros(head.m, dtype=F64, device=dev)
    sw = torch.zeros((), dtype=F64, device=dev)
    off = head.off.cpu().numpy()
    for a in range(0, coords.shape[0], int(rows)):
        c = torch.as_tensor(coords[a:a + rows], dtype=F64).to(dev)
        wt = torch.as_tensor(weight[a:a + rows], dtype=F64).to(dev)
        row, win, v, known, _, _ = pairs(head.keys, head.L, head.origin, c)
        w = wt * known.to(F64)
        sw += w.sum()
        wn = win.cpu().numpy()
        o = np.argsort(wn, kind='stable')
        ws = wn[o]
        for x in np.unique(ws):
            s_all = torch.as_tensor(o[np.searchsorted(ws, x):np.searchsorted(ws, x, side='right')], device=dev)
            lo, hi = int(off[x]), int(off[x + 1])
            k = hi - lo
            step = max(1, int(block_elems) // max(k, 1))
            for b in range(0, len(s_all), step):
                s_ = s_all[b:b + step]
                kern = v[s_][:, None] * G.matern32(G.dist(c[row[s_]], head.Z[lo:hi]), head.length)
                sk[lo:hi] += kern.T @ w[row[s_]]
    return sk, sw


def fit_centring(head, coords, weight, **kw):
    """A copy of `head` centred by the known-coordinate training mean (LocalHead.fit_centring, memory-bounded)."""
    sk, sw = centring_sums(head, coords, weight, **kw)
    return head.with_centring(sk, sw)


# ============================================================================================================ entry
def feature_for(cache, length, directory, device='cpu', origin=None, rule=None, construction_name=None, log=None,
                fpt_device=None, head_device=None, block_elems=BLOCK_ELEMS, check=None):
    """geographic.feature_for for every screen length: the features of one length on the training cache, built once and
    loaded by identity. 'registered' runs geographic.feature_for's construction (identity, LocalBuilder with the 8,192 pool,
    geo_local.refine on the 65,536-capture panel, centring, final admission) so that its stored features load and a rebuild
    is identical; 'D1' / 'D1+D2' build with FullPoolBuilder and the window-by-window refine, audited on the panel (D1) or
    on every known-coordinate fit capture (D2), centred window by window, with a final admission on the same audit set.
    device: refinement, centring and checks; fpt_device: the traversal (default device); head_device: the final LocalHead
    (default device). Returns (centred LocalHead, record)."""
    from .store import atomic_json, sha
    log = log or (lambda r: print(f'[{time.strftime("%H:%M:%S")}] length {length}: {r}', flush=True))
    xy = np.asarray(cache.a['coords'])
    weight = np.asarray(cache.a['weight']) * np.asarray(cache.a['delta'])
    known = weight > 0
    panel = GL.audit_panel(np.asarray(cache.a['capture'])[known], 'geo-fit-feature-audit')
    audit, aw = xy[known][panel], weight[known][panel]
    factor, probes = GL.lattice_factor()
    origin = (0.0, 0.0) if origin is None else origin
    cons = construction_name or construction(length)
    identity = dict(cache=cache.meta['identity'], length=float(length), doublings=0, origin=list(origin), factor=factor,
                    code=sha(Path(GL.__file__)))
    if cons != 'registered':
        identity.update(construction=cons, construction_code=MODULE_SHA,
                        thresholds=dict(registered_above=REGISTERED_ABOVE, d1_above=D1_ABOVE))
    directory = Path(directory)
    manifest = directory / 'admission.json'
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record['identity'] == identity:
            return GL.LocalHead.load(directory / 'features', device=head_device or device), record
    if check is not None:
        check()
    t0 = time.time()
    cw = torch.as_tensor(xy, dtype=F64)
    ww = torch.as_tensor(weight, dtype=F64)
    if cons == 'registered':
        builder = GL.LocalBuilder(xy[known], length, factor, GL.LANDMARKS, GL.POOL, origin, GL.JITTER, device)
        head, admission = GL.refine(builder, audit, aw, log=log)
        if not admission['admitted']:
            raise RuntimeError(f'Geographic approximation incomplete at {length}m: {admission["status"]}')
        head = builder.head().fit_centring(cw.to(device), ww.to(device))
        final = GL.admission(head.omitted_variance(torch.as_tensor(audit)), aw)
        audited = len(panel)
    else:
        if 'D2' in cons:
            audit, aw = xy[known], weight[known]
        builder = FullPoolBuilder(xy[known], length, factor, GL.LANDMARKS, origin, GL.JITTER, fpt_device or device)
        log(dict(builder='D1 hierarchies', windows=builder.n_windows, unique=int(len(builder.cu)),
                 seconds=round(time.time() - t0, 1)))
        admission = refine(builder, audit, aw, log=log, device=device, block_elems=block_elems)
        if not admission['admitted']:
            raise RuntimeError(f'Geographic approximation incomplete at {length}m: {admission["status"]}')
        head = builder.head(head_device or device)
        head = fit_centring(head, xy, weight, block_elems=block_elems)
        final = GL.admission(omitted_variance(head, audit, device=head.device, block_elems=block_elems), aw)
        audited = len(aw)
    if not final['ok']:
        raise RuntimeError('Refined head did not retain numerical admission')
    record = dict(identity=identity, admission=admission, final=final, localization=probes, summary=head.summary(),
                  all_training_coordinates=True, fit_captures=int(known.sum()), audit_captures=int(audited), rule=rule,
                  construction=cons, seconds=time.time() - t0,
                  audit_population='65,536-capture hash panel geo-fit-feature-audit' if 'D2' not in cons
                  else 'every known-coordinate fit capture (D2)')
    directory.mkdir(parents=True, exist_ok=True)
    head.save(directory / 'features')
    atomic_json(manifest, record)
    return head, record

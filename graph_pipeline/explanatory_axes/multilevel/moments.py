"""Capture-weighted moments, Gram matrices, spectra and PCA ladders (stages moments.accumulate, moments.spectra).

Estimands (spec §3, §4.1, §8; review §6; contract R11, R12, R21, R33; solver_engine_review I2, I8, 2.4, 2.6):
  token weight w_ic = u_ic / P with u_ic = 1/(|V_p| n_i) (P supported captures of the stream; spec §3), so per stream
    pi_c = Σ_i w_ic,  mu_c = Σ_i w_ic x_ic / pi_c (cells with pi_c = 0 take mu, spec §4.1),  mu = Σ_c pi_c mu_c,
    G_w = Σ_i Σ_c w_ic x_ic x_icᵀ,
    S = G_w − Σ_c pi_c mu_c mu_cᵀ (cell-centred; the α = 0 basis of spec §4.2) and
    S_tot = G_w − mu muᵀ (globally centred; the matched control of the national PCA, spec §2): R33, solver I8.
  Every pass also keeps the token-weighted cell sums Σ_i x_ic (u = 1), so each stream has its token-weighted means (spec
  §3: "Report token-weighted coverage separately with its own mean and denominator"); the selection stream also carries
  the token-weighted Gram (weight 1/N_tokens; R12 companion).
Products are UNNORMALISED sums with their normalisers (P captures, N tokens): fit = fitA + fitB is an exact addition.
A pass is bound to its views, weights, input identity (flat-archive record, subset-archive content) and the code that
defines its sums (accumulation_code: this module's accumulation functions, the reused scatter module and the archive
reader code they reach), so a changed input, weight or reader never reuses a stale Gram, and readers refuse products of
other accumulation code.
Ladders (R11, R12, review §6): T(H) = A_sel||x − mu_c − W Wᵀ(x − mu_c)||² for every prefix W of a training eigenbasis,
from diag(Vᵀ G_sel V) and the selection cell sums (no token pass); primary denominator D2 = A_sel||x − mu||², companions
D3 = A_sel||x − mu_c||² and the token-weighted curves; mu, mu_c are the training stream's, never the evaluation's.
moments.spectra is resumable per eigendecomposition (unit receipts eig_<name>.json).
"""
from __future__ import annotations
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import config as C
from .store import (StageRefused, require, log, atomic_json, atomic_npz, atomic_npy, digest, sha, fast_identity,
                    same_identity, rss_gb, stream as hstream)

CELLS = C.CELLS
STREAMS = ('fitA', 'fitB', 'dev', 'selection')
# (stream, weighting, store kind, reader): one D×D accumulator resident at a time, streams in sequence
PASSES = (('fitA', 'capture', 'out', 'flat'), ('fitB', 'capture', 'out', 'flat'), ('dev', 'capture', 'fast', 'subset'),
          ('selection', 'capture', 'fast', 'subset'), ('selection', 'token', 'fast', 'subset'))
KIND = {'fitA': 'out', 'fitB': 'out', 'dev': 'fast', 'selection': 'fast'}
COMBINED = {'fit': ('fitA', 'fitB')}
METHOD = 'index_put'       # sorted scatter: deterministic on CUDA (598 vs 621 M pairs/s for atomic index_add, national pilot)
ROW_BLOCK = 1024           # rows of a memmapped Gram per block in the ladder products
FULL_EIG_MAX = 8192        # full eigenvectors up to this D; beyond, the leading max(2·max H rung, 1024)
TARGETS = (0.5, 0.75, 0.9, 0.95, 0.99)
BASES = (('fit_cell', 'fit', 'cell'), ('fit_global', 'fit', 'global'), ('dev_cell', 'dev', 'cell'))
CHECK_RTOL = 1e-9          # pass self-checks: capture mass vs P, tr G vs Σ u||x||² (float64 sums)
EIG_RESIDUAL_RTOL = 1e-8   # engineering refusal bound on max_j ||S v_j − λ_j v_j|| / λ_1 (backward-stable solvers: ~n·eps)
# summary curves of every ladder title: (name, ladder variant, reconstruction ('recon' = the title's), denominator)
CURVES = (('primary_capture_D2', 'capture', 'recon', 'D2'), ('capture_D3', 'capture', 'cell', 'D3'),
          ('token_D2', 'token_own', 'recon', 'D2'), ('token_D3', 'token_own', 'cell', 'D3'),
          ('token_capture_centres_D2', 'token', 'recon', 'D2'), ('token_capture_centres_D3', 'token', 'cell', 'D3'),
          ('token_eval_mean', 'token_eval', 'glob', 'D2'))
VARIANT_TEXT = dict(
    capture='capture weights (R12 primary); training ({cent}) capture-weighted means',
    token_own='token weights; training ({cent}) token-weighted means: spec §3 "Report token-weighted coverage separately '
              'with its own mean and denominator" (literal reading adopted here)',
    token='token weights; training ({cent}) capture-weighted means (alternative reading: the capture centres of the '
          'primary)',
    token_eval='token weights; the evaluation stream\'s own token-weighted mean (alternative reading: spec §8 '
               '"population-centered ... compute the corresponding token-weighted denominator separately"; descriptive)')
RECON_TEXT = dict(cell='m_c + W Wᵀ(x − m_c)', glob='m + W Wᵀ(x − m)')
DEN_TEXT = dict(D2='A||x − m||² (the curve\'s weights and global centre m)', D3='A||x − m_c||² (its cell centres m_c)')


def _gram():
    """scripts/one_off/sparse_atom_full_gram (accumulate, symmetrize, gpu_device), imported lazily (it pulls a chain)."""
    for p in (str(C.GP), str(C.OO)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import sparse_atom_full_gram as G
    return G


def device_of(args):
    """torch device of --device cpu|cuda; cuda asserts the single visible card (sparse_atom_full_gram.gpu_device)."""
    import torch
    if (getattr(args, 'device', None) or 'cpu') == 'cpu':
        return torch.device('cpu'), 'cpu'
    card = getattr(args, 'card', None)
    if card is None:
        vis = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        require(vis.isdigit(), f'--device cuda needs exactly one visible card (CUDA_VISIBLE_DEVICES={vis!r})')
        card = int(vis)
    return _gram().gpu_device(int(card))


def set_threads(args):
    """Torch CPU threads from --threads (NUMERICS cpu_threads by default); BLAS threads are capped by threadpoolctl."""
    import torch
    n = int(getattr(args, 'threads', None) or C.NUMERICS['cpu_threads'])
    torch.set_num_threads(n)
    return n


def atom_map(store, archive=None):
    """(int32 (32768,) map with −1 = dropped, sha256) of a compacted generation; (None, None) at full dimension."""
    gen = store.gen
    if int(gen.atom_dim) == C.D_ATOMS:
        return None, None
    if archive is None:
        try:
            from . import archive
        except ImportError:
            archive = None
    fn = getattr(archive, 'load_atom_map', None)
    amap = fn(store) if fn else None
    for p in ([] if amap is not None else [Path(gen.fast) / 'atom_map.npy', store.out / 'atom_map.npy']):
        if p.exists():
            amap = np.load(p)
            break
    require(amap is not None, f'{gen.name}: atom_dim {gen.atom_dim} < {C.D_ATOMS} but no atom map (subsets stage)')
    amap = np.asarray(amap)
    kept = amap[amap >= 0]
    require(amap.shape == (C.D_ATOMS,) and amap.dtype.kind == 'i' and kept.size == gen.atom_dim
            and np.array_equal(np.sort(kept), np.arange(gen.atom_dim)), 'atom map must be a bijection onto [0, atom_dim)')
    amap = amap.astype(np.int32)
    return amap, hashlib.sha256(amap.astype('<i4').tobytes()).hexdigest()


def array_sha(a):
    """sha256 of an array's float64 little-endian bytes (identity of the per-view weights a pass sums with)."""
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()

# ------------------------------------------------------------------------------------------------------------ code identity
def _code_names(co):
    """Global and attribute names of a code object and of its nested code objects (lambdas, comprehensions, inner defs)."""
    out = set(co.co_names)
    for c in co.co_consts:
        if inspect.iscode(c):
            out |= _code_names(c)
    return out


def code_closure(roots, modules):
    """Source text of the roots and, transitively, of every function or class of `modules` they reference by name (methods,
    properties and nested code included; `module.name` references resolved), with the repr (arrays: sha256) of the plain
    module constants they reference: the code a product depends on, so an unrelated edit elsewhere in the same files does
    not stale it (review: hashing all of archive.py discarded about one GPU-hour of valid passes on any archive edit)."""
    mods = {m.__name__ for m in modules}
    seen, consts, parts, todo = set(), set(), [], list(roots)
    while todo:
        obj = todo.pop(0)
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        parts.append(f'# {obj.__module__}.{obj.__qualname__}\n{inspect.getsource(obj)}')
        fns = [obj] if inspect.isfunction(obj) else [getattr(v, '__func__', v) for v in vars(obj).values()]
        fns = [g for v in fns for g in ((v.fget, v.fset, v.fdel) if isinstance(v, property) else (v,)) if inspect.isfunction(g)]
        glb = vars(sys.modules[obj.__module__])
        names = sorted({n for f in fns for n in _code_names(f.__code__)})
        via = [vars(x) for x in (glb.get(n) for n in names) if inspect.ismodule(x) and x.__name__ in mods]
        for n in names:
            x = next((g[n] for g in [glb] + via if n in g), None)
            if (inspect.isfunction(x) or inspect.isclass(x)) and getattr(x, '__module__', None) in mods:
                todo.append(x)
            elif (isinstance(x, (bool, int, float, complex, str, bytes, tuple, frozenset, list, dict, np.ndarray))
                  and not n.startswith('__') and (obj.__module__, n) not in consts):
                consts.add((obj.__module__, n))
                parts.append(f'{obj.__module__}:{n} = ' + (
                    f'ndarray {x.dtype.str} {x.shape} {hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}'
                    if isinstance(x, np.ndarray) else repr(x)))
    return '\n'.join(parts)

# ------------------------------------------------------------------------------------------------------------ accumulation
def _checksum(a, chunk=1 << 24):
    """Exact-order float64 content checksum (sum, sum of |x|) of a flat array, chunked (no full temporary)."""
    s = t = 0.0
    for i in range(0, a.size, chunk):
        x = a[i:i + chunk]
        s += float(x.sum()); t += float(np.abs(x).sum())
    return [s, t]


def symmetrize_blocked(R, block=4096):
    """G = R + Rᵀ − diag(R) in place on the upper-form accumulator (sparse_atom_full_gram.accumulate), one block pair at
    a time: no D×D temporary, bit-identical to sparse_atom_full_gram.symmetrize (a + b is commutative, 2a − a = a)."""
    n = R.shape[0]
    for a in range(0, n, block):
        b = min(n, a + block)
        d = R[a:b, a:b]
        x = d + d.T
        x[np.diag_indices_from(x)] -= np.diag(d)
        R[a:b, a:b] = x
        for c in range(b, n, block):
            e = min(n, c + block)
            x = R[a:b, c:e] + R[c:e, a:b].T
            R[a:b, c:e] = x
            R[c:e, a:b] = x.T
    return R


class Accumulator:
    """Unnormalised moments of one pass: upper-form Gram R (G = R + Rᵀ − diag R), per-cell sums, mass and counts.

    Token weight u = 1/(|V_p| n_i) for weighting 'capture' (w = u/P, spec §3) and u = 1 for 'token' (w = u/N, R12). The
    Gram takes √u on the token values (sparse_atom_full_gram.accumulate pair scatter); the cell sums are kept under u (cs)
    and under u = 1 (cs_tok: the token-weighted means of spec §3, "its own mean"). Every sum is float64 and is added in a
    fixed order (units in plan order, batches in reader order, pairs in entry order; 'index_put' is a sorted, hence
    deterministic, scatter on CUDA and a serial loop on CPU), so a resumed pass reproduces the uninterrupted sums wherever
    its checkpoints fell.
    """

    def __init__(self, dim, device, weighting, method=METHOD, budget=None):
        import torch
        require(weighting in ('capture', 'token'), f'unknown weighting {weighting}')
        self.dim, self.device, self.weighting, self.method = int(dim), device, weighting, method
        self.budget = int(budget or C.NUMERICS['pair_budget'])
        self.R = torch.zeros(self.dim * self.dim, dtype=torch.float64, device=device)
        self.cs = torch.zeros(CELLS * self.dim, dtype=torch.float64, device=device)
        self.cs_tok = torch.zeros(CELLS * self.dim, dtype=torch.float64, device=device)
        self._scratch = torch.zeros(self.dim, dtype=torch.float64, device=device)
        self._host = None
        self.mass, self.sq, self.tokens = np.zeros(CELLS), np.zeros(CELLS), np.zeros(CELLS, np.int64)
        self.n_views = self.nnz = 0
        self.views_mass = 0.0

    def _scatter(self, acc, flat, vals):
        import torch
        i = torch.from_numpy(np.ascontiguousarray(flat, np.int64)).to(self.device)
        v = torch.from_numpy(np.ascontiguousarray(vals, np.float64)).to(self.device)
        if self.method == 'index_add':
            acc.index_add_(0, i, v)
        else:
            acc.index_put_((i,), v, accumulate=True)

    def add(self, b):
        """Add one schema.ViewBatch: R += Σ u x xᵀ, cell sums += Σ u x and Σ x, mass_c += Σ u, sq_c += Σ u ||x||², tokens_c."""
        T = int(b.n_tokens)
        self.n_views += int(b.n_views)
        self.views_mass += float(np.sum(np.asarray(b.omega, np.float64)))
        if T == 0:
            return
        ptr = np.asarray(b.indptr, np.int64)
        require(ptr[0] == 0, 'ViewBatch.indptr must start at 0')
        cnt = np.diff(ptr)
        nnz = int(ptr[-1])
        cell = np.asarray(b.tok_cell, np.int64)
        u = ((np.asarray(b.omega, np.float64) / np.asarray(b.n_cells, np.float64))[np.asarray(b.tok_view, np.int64)]
             if self.weighting == 'capture' else np.ones(T))
        tok = np.repeat(np.arange(T), cnt)
        val = np.asarray(b.val, np.float64)[:nnz]
        if nnz:
            idx = np.ascontiguousarray(np.asarray(b.idx)[:nnz], np.int32)
            require(int(idx.min()) >= 0 and int(idx.max()) < self.dim, f'atom index outside [0, {self.dim})')
            un = u[tok]
            g = val * np.sqrt(un) if self.weighting == 'capture' else val
            _gram().accumulate(self.R, self._scratch, 0, ptr, idx, g, self.dim, self.method, self.budget)
            key = cell[tok] * self.dim + idx
            self._scatter(self.cs, key, val * un)
            self._scatter(self.cs_tok, key, val)
        sqn = np.bincount(tok, weights=val * val, minlength=T)
        self.mass += np.bincount(cell, weights=u, minlength=CELLS)
        self.sq += np.bincount(cell, weights=u * sqn, minlength=CELLS)
        self.tokens += np.bincount(cell, minlength=CELLS)
        self.nnz += nnz

    def host_R(self):
        """The accumulator as a flat float64 numpy array (shares memory on CPU; one reused host buffer on CUDA)."""
        import torch
        if self.device.type == 'cpu':
            return self.R.numpy()
        if self._host is None:
            self._host = np.empty(self.R.numel(), np.float64)
        torch.from_numpy(self._host).copy_(self.R)
        return self._host

    def counts(self):
        return dict(n_views=int(self.n_views), n_tokens=int(self.tokens.sum()), nnz=int(self.nnz),
                    views_mass=float(self.views_mass))

    def sums(self):
        return dict(cell_sums=self.cs.cpu().numpy().reshape(CELLS, self.dim).copy(),
                    cell_sums_token=self.cs_tok.cpu().numpy().reshape(CELLS, self.dim).copy(), mass=self.mass.copy(),
                    sq=self.sq.copy(), tokens=self.tokens.copy(),
                    counts=np.array([self.n_views, int(self.tokens.sum()), self.nnz], np.int64),
                    views_mass=np.float64(self.views_mass))

    def save(self, ck, units, isha, store, kind):
        """Versioned checkpoint R_<k>.npy + sums_<k>.npz, then ckpt.json (the commit point), then the older version."""
        ck.mkdir(parents=True, exist_ok=True)
        k = len(units)
        R = self.host_R()
        store.require_space(kind, R.nbytes + CELLS * self.dim * 8 + (1 << 20))
        rp, sp = ck / f'R_{k:06d}.npy', ck / f'sums_{k:06d}.npz'
        atomic_npy(rp, R)
        atomic_npz(sp, **self.sums())
        old = json.loads((ck / 'ckpt.json').read_text()) if (ck / 'ckpt.json').exists() else None
        atomic_json(ck / 'ckpt.json', dict(ident_sha=isha, units=list(units), n_units=k, R=fast_identity(rp),
                                           sums=fast_identity(sp, full=True), checksum=_checksum(R), counts=self.counts(),
                                           written=time.time()))
        for key in ('R', 'sums'):
            if old and Path(old[key]['path']) != (rp if key == 'R' else sp).resolve():
                Path(old[key]['path']).unlink(missing_ok=True)

    def load(self, ck, isha):
        """Reload and re-verify a checkpoint (plan identity, unit count, sampled sha256 + checksum of R, sha256 of sums)."""
        import torch
        meta = json.loads((ck / 'ckpt.json').read_text())
        require(meta['ident_sha'] == isha, f'{ck}: checkpoint of another plan (views, code, method or device changed); '
                                           'rerun with --rebuild')
        require(len(meta['units']) == meta['n_units'] and len(set(map(str, meta['units']))) == meta['n_units'],
                f'{ck}: checkpoint unit list does not match its count')
        for key in ('R', 'sums'):
            require(same_identity(meta[key], deep=True), f'{ck}: checkpoint {key} changed or missing')
        R = np.load(meta['R']['path'])
        require(R.shape == (self.dim * self.dim,) and R.dtype == np.float64, f'{ck}: checkpoint R has the wrong shape')
        require(_checksum(R) == meta['checksum'], f'{ck}: checkpoint R checksum mismatch')
        with np.load(meta['sums']['path']) as z:
            cs, cst, mass, sq, tokens, counts, vm = (z[k] for k in ('cell_sums', 'cell_sums_token', 'mass', 'sq', 'tokens',
                                                                     'counts', 'views_mass'))
        require(cs.shape == cst.shape == (CELLS, self.dim) and int(counts[1]) == int(tokens.sum())
                and int(counts[0]) == meta['counts']['n_views'], f'{ck}: checkpoint counts inconsistent')
        self.R.copy_(torch.from_numpy(R))
        self.cs.copy_(torch.from_numpy(np.ascontiguousarray(cs).reshape(-1)))
        self.cs_tok.copy_(torch.from_numpy(np.ascontiguousarray(cst).reshape(-1)))
        self.mass[:], self.sq[:], self.tokens[:] = mass, sq, tokens
        self.n_views, self.nnz, self.views_mass = int(counts[0]), int(counts[2]), float(vm)
        return list(meta['units'])

    def finish(self, d, store, kind):
        """Symmetrize and write gram.npy (D×D float64, unnormalised) and sums.npz; returns identities and checks."""
        R = self.host_R().reshape(self.dim, self.dim)
        symmetrize_blocked(R)
        store.require_space(kind, R.nbytes + CELLS * self.dim * 8 + (1 << 20))
        tr = float(np.trace(R))
        atomic_npy(d / 'gram.npy', R)
        s = self.sums()
        atomic_npz(d / 'sums.npz', **s)
        sq = float(s['sq'].sum())
        return dict(products=dict(gram=fast_identity(d / 'gram.npy'), sums=fast_identity(d / 'sums.npz', full=True)),
                    checks=dict(trace_gram=tr, trace_sq=sq, trace_rel_diff=abs(tr - sq) / max(abs(sq), 1e-300),
                                mass_total=float(s['mass'].sum()), views_mass=float(self.views_mass)))


def pass_dir(store, kind, stream, weighting):
    """Directory of one pass: <kind>/moments/<stream>/<weighting>/ (gram.npy, sums.npz, pass.json, ckpt/)."""
    return store.path(kind, 'moments', stream, weighting, 'pass.json').parent


def _clear(d, what='all'):
    """Remove a pass's products ('products'), its checkpoint ('ckpt') or both ('all')."""
    if what in ('all', 'products'):
        for n in ('pass.json', 'gram.npy', 'sums.npz'):
            (d / n).unlink(missing_ok=True)
    ck = d / 'ckpt'
    if what in ('all', 'ckpt') and ck.exists():
        for p in ck.iterdir():
            p.unlink()
        ck.rmdir()


def accumulation_code():
    """Identity of the code that defines a pass's sums, bound in every pass identity and re-checked by every reader: this
    module's accumulation and plan functions (Accumulator, run_pass, the weights of view_mass, the units of flat_units /
    subset_units), the reused scatter module (sparse_atom_full_gram.py, whole file) and the archive reader functions and
    classes they reach (code_closure), not the rest of archive.py. Edits to the spectra code do not stale the Gram passes."""
    from . import archive, schema
    roots = (Accumulator, run_pass, check_pass, symmetrize_blocked, _checksum, view_mass, flat_units, subset_units,
             archive.flat_batches, archive.FlatArchive, archive.SubsetArchive)
    h = hashlib.sha256(code_closure(roots, (sys.modules[__name__], archive, schema)).encode())
    h.update(sha(C.OO / 'sparse_atom_full_gram.py').encode())
    return h.hexdigest()


def check_pass(rec):
    """A pass record's self-checks (capture mass = P; tr G = Σ u||x||²), asserted when it is written and whenever reused."""
    c, s = rec['checks'], f"{rec['stream']}/{rec['weighting']}"
    require(c['trace_rel_diff'] < CHECK_RTOL, f'{s}: tr G != Σ u||x||² ({c})')
    if rec['weighting'] == 'capture' and rec['counts']['n_captures']:
        require(abs(c['mass_minus_P_rel']) < CHECK_RTOL, f'{s}: capture mass {c["mass_total"]} != P')
    return rec


def run_pass(store, kind, stream, weighting, units, dim, device, ident, every=None, pg=None, interrupt=None,
             method=METHOD, rebuild=False, budget=None, every_s=None, n_units=None):
    """Accumulate one (stream, weighting) pass unit by unit with checkpoints; returns its record (pass.json).

    units: iterable of (unit_id, factory) in plan order, factory() -> iterable of schema.ViewBatch; n_units: its length
    (len(units) when omitted). ident: the caller's plan identity (views, weights, input identity, units, ...), to which the
    pass adds stream, weighting, dimension, method, device and accumulation_code(); verified products of the same identity
    are reused with their recorded checks re-asserted. Checkpoints after every `every` units and/or `every_s` seconds
    (NUMERICS checkpoint_every_s when neither is given), never after the last unit. Resumable: the latest checkpoint is
    re-verified (plan identity, unit prefix and count, hashes, checksum) and the remaining units are added in the same
    order, so the sums are bit-identical wherever the checkpoints fell. interrupt(n_done) is a test hook called after each
    unit (raise to simulate a crash).
    """
    import torch
    d = pass_dir(store, kind, stream, weighting)
    ck = d / 'ckpt'
    if pg:
        pg.checkpoint = str(ck)
    if n_units is None and hasattr(units, '__len__'):
        n_units = len(units)
    if every is None and every_s is None:
        every_s = float(C.NUMERICS['checkpoint_every_s'])
    ident = dict(ident, stream=stream, weighting=weighting, dim=int(dim), method=method, device=device.type,
                 pair_budget=int(budget or C.NUMERICS['pair_budget']), code=accumulation_code())
    isha = digest(ident)
    if rebuild:
        _clear(d)
    if (d / 'pass.json').exists():
        rec = json.loads((d / 'pass.json').read_text())
        if rec.get('ident_sha') == isha and all(same_identity(v) for v in rec['products'].values()):
            check_pass(rec)
            log('moments.accumulate', f'{stream}/{weighting}: verified pass products reused')
            if pg:
                pg.update(add=rec['units'], force=True)
            return rec
        log('moments.accumulate', f'{stream}/{weighting}: existing pass products not reusable; recomputing')
        _clear(d, 'products')            # a checkpoint of the current plan is kept (and re-verified below)
    store.require_space(kind, 2 * dim * dim * 8 + 5 * CELLS * dim * 8)
    acc = Accumulator(dim, device, weighting, method, budget)
    done = acc.load(ck, isha) if (ck / 'ckpt.json').exists() else []
    resumed = len(done)
    if resumed:
        log('moments.accumulate', f'{stream}/{weighting}: resumed from a verified checkpoint at {resumed} units')
        if pg:
            pg.update(add=resumed, force=True)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t0, tok0, nnz0, k, since, nck = time.time(), int(acc.tokens.sum()), acc.nnz, 0, 0, 0
    last = t0
    for uid, factory in units:
        if k < resumed:
            require(str(uid) == str(done[k]), f'{stream}/{weighting}: checkpoint unit {done[k]} != plan unit {uid} at {k}')
            k += 1
            continue
        for b in factory():
            acc.add(b)
        done.append(uid); k += 1; since += 1
        if (n_units is None or k < n_units) and ((every and since >= every)
                                                  or (every_s is not None and time.time() - last >= every_s)):
            acc.save(ck, done, isha, store, kind); since = 0; nck += 1; last = time.time()
        if interrupt:
            interrupt(len(done))
        if pg:
            el = max(time.time() - t0, 1e-9)
            pg.update(add=1, current_pass=f'{stream}/{weighting}', pass_units=len(done),
                      tokens_per_s=(int(acc.tokens.sum()) - tok0) / el, nnz_per_s=(acc.nnz - nnz0) / el,
                      peak_vram_gb=(torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else None))
    require(k >= resumed, f'{stream}/{weighting}: the plan has {k} units but the checkpoint lists {resumed}')
    require(n_units is None or k == n_units, f'{stream}/{weighting}: {k} units read, the plan has {n_units}')
    if cuda:
        torch.cuda.synchronize(device)
    secs = time.time() - t0
    rec = acc.finish(d, store, kind)
    c = acc.counts()
    rec.update(stream=stream, weighting=weighting, ident=ident, ident_sha=isha, units=len(done), unit_ids=list(done),
               counts=dict(c, n_captures=int(ident.get('n_captures', 0))), resumed_from=resumed,
               checkpoints_written=nck, checkpoint_rule=dict(every_units=every, every_s=every_s, never_after_last=True),
               seconds=secs, tokens_per_s=(c['n_tokens'] - tok0) / max(secs, 1e-9),
               nnz_per_s=(c['nnz'] - nnz0) / max(secs, 1e-9),
               peak_vram_gb=(torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else None), memory=rss_gb(),
               normalisation=('u = 1/(|V_p| n_i); normaliser P = n_captures' if weighting == 'capture'
                              else 'u = 1; normaliser N = n_tokens') + '; cell_sums_token under u = 1')
    if weighting == 'capture' and rec['counts']['n_captures']:
        P = rec['counts']['n_captures']
        rec['checks'].update(mass_minus_P_rel=(rec['checks']['mass_total'] - P) / P,
                             views_mass_minus_P_rel=(rec['checks']['views_mass'] - P) / P)
    check_pass(rec)
    atomic_json(d / 'pass.json', rec)
    _clear(d, 'ckpt')
    return rec

# ------------------------------------------------------------------------------------------------------------ the plan
def view_mass(views):
    """Unnormalised view mass 1/|V_p| aligned with the rows (|V_p| = the capture's views in this stream) and P.

    All supported canonical views of a capture belong to one stream (captures follow groups; halves and the development
    sample take whole captures), so |V_p| counted here is the capture's; it is checked against the stream omega."""
    cap = views['capture_id'].to_numpy(np.int64)
    _, inv, cnt = np.unique(cap, return_inverse=True, return_counts=True)
    om = 1.0 / cnt[inv].astype(np.float64)
    if 'omega' in views.columns:
        ref = views['omega'].to_numpy(np.float64) * len(cnt)
        require(np.allclose(ref, om, rtol=1e-9, atol=0), 'stream omega != 1/(P |V_p|): a capture is split across streams')
    return om, int(len(cnt))


def views_sha(views):
    """sha256 of a stream's view identities (global_index, capture_id, usable_bits): binds a pass to its split."""
    h = hashlib.sha256()
    for c in ('global_index', 'capture_id', 'usable_bits'):
        if c in views.columns:
            h.update(np.ascontiguousarray(views[c].to_numpy()).tobytes())
    return h.hexdigest()


def check_halves(a, b, fit):
    """fit = fitA ∪ fitB, disjoint by capture (the exact-addition premise of the fit moments)."""
    ga, gb, gf = (x['global_index'].to_numpy(np.int64) for x in (a, b, fit))
    require(len(ga) + len(gb) == len(gf) and np.array_equal(np.sort(np.concatenate([ga, gb])), np.sort(gf)),
            f'fit views ({len(gf)}) != fitA ({len(ga)}) + fitB ({len(gb)}): every fit capture needs a half')
    require(np.intersect1d(a['capture_id'].to_numpy(), b['capture_id'].to_numpy()).size == 0,
            'a capture lies in both halves')


def flat_units(archive, flat, views, omega, rows, batch_views, amap):
    """Archive parts holding views of the stream, in part order: (part index, lazy batch factory)."""
    gi = views['global_index'].to_numpy(np.int64)
    require(np.all(np.diff(gi) > 0), 'stream views must be sorted by global_index')
    lo, hi = np.searchsorted(gi, rows[:, 0]), np.searchsorted(gi, rows[:, 1])
    return [(int(j), (lambda a=int(lo[j]), b=int(hi[j]): archive.flat_batches(flat, views.iloc[a:b], omega[a:b],
                                                                               batch_views, amap)))
            for j in np.flatnonzero(hi > lo)]


def subset_units(sub, omega, batch_views):
    """Batches of a subset archive in archive order: (batch ordinal, factory)."""
    for k, b in enumerate(sub.batches(batch_views, omega)):
        yield k, (lambda b=b: (b,))


def flat_input_identity(flat):
    """Content identity of the flat archive by record (FlatArchive.identity): complete.json, which records the sha256 of
    every archive product, and layout.json, with the counts; not the path, so a relocated archive keeps its passes."""
    x = flat.identity()
    return {k: x[k] for k in ('complete_sha256', 'layout_sha256', 'rows', 'tokens', 'nnz', 'parts')}


def subset_input_identity(sub):
    """Content identity of a subset archive: its manifest's plan hash (build code, views, source-archive identity, atom
    map), content hash (sha256 of every written chunk range) and views.parquet sha256."""
    m = sub.manifest
    return {k: m.get(k) for k in ('plan_sha256', 'content_sha256', 'views_parquet_sha256', 'code_sha256', 'dim',
                                  'atom_map_sha256')}


def run_accumulate(store, args):
    """Stage moments.accumulate: five passes (fitA, fitB from the flat archive; dev, selection and its token-weighted
    companion from the subset archives), resumable per unit, one D×D accumulator resident at a time (solver 2.6). Each
    pass is bound to its views, weights (omega), input identity and accumulation code; checkpoints every NUMERICS
    checkpoint_every_s seconds (contract, Numerical settings), never after a pass's last unit."""
    from . import identity, archive
    gen = store.gen
    t0 = time.time()
    store.verify('subsets')
    split = (store.read_receipt('partitions') or {}).get('split_sha256')
    threads = set_threads(args)
    device, devname = device_of(args)
    amap, amap_sha = atom_map(store, archive)
    D, bv, rebuild = int(gen.atom_dim), int(C.NUMERICS['view_batch']), bool(getattr(args, 'rebuild', False))
    every_s = float(os.environ.get('MLAXES_CHECKPOINT_EVERY_S', C.NUMERICS['checkpoint_every_s']))   # engineering only
    cols = ['usable_bits', 'n_usable']                       # + global_index, capture_id, n_views_capture, omega
    views = {s: identity.load_views(store, s, columns=cols) for s in STREAMS}
    check_halves(views['fitA'], views['fitB'], identity.load_views(store, 'fit', columns=['capture_id']))
    flat, fid, plans = None, None, []
    for stream, weighting, kind, source in PASSES:
        v = views[stream]
        if source == 'flat':
            if flat is None:
                flat = archive.open_flat()
                fid = flat_input_identity(flat)
            rows = np.stack([flat.row_start, flat.row_end], 1)          # parts in row order
            om, P = view_mass(v)
            units = flat_units(archive, flat, v, om, rows, bv, amap)
            n_units, udesc, inp = len(units), [u for u, _ in units], fid
        else:
            sub = archive.SubsetArchive(Path(gen.fast) / stream)
            sv = sub.views
            require(np.array_equal(np.sort(sv['global_index'].to_numpy(np.int64)), np.sort(v['global_index'].to_numpy())),
                    f'{stream}: subset archive views differ from the partition views')
            om, P = view_mass(sv)
            units = subset_units(sub, om, bv)
            n_units, udesc, inp = -(-len(sv) // bv), dict(n_views=int(len(sv)), batch_views=bv), subset_input_identity(sub)
        plans.append(dict(stream=stream, weighting=weighting, kind=kind, units=units, n_units=n_units, P=P,
                          ident=dict(views_sha=views_sha(v), omega_sha256=array_sha(om), atom_map_sha=amap_sha,
                                     source=source, input=inp, units=udesc, batch_views=bv, n_captures=P,
                                     n_views=int(len(v)))))
    recs = []
    first = plans[0]
    with store.progress('moments.accumulate', total=sum(p['n_units'] for p in plans), unit='units',
                        checkpoint=str(pass_dir(store, first['kind'], first['stream'], first['weighting']) / 'ckpt'),
                        dependency='subsets') as pg:
        for p in plans:
            log('moments.accumulate', f"{p['stream']}/{p['weighting']}: {p['n_units']} units, {p['ident']['n_views']} "
                                      f"views, P={p['P']} on {devname}")
            recs.append(run_pass(store, p['kind'], p['stream'], p['weighting'], p['units'], D, device, p['ident'],
                                 pg=pg, rebuild=rebuild, every_s=every_s, n_units=p['n_units']))
    products = [pass_dir(store, p['kind'], p['stream'], p['weighting']) / n for p in plans
                for n in ('gram.npy', 'sums.npz', 'pass.json')]
    keys = ('stream', 'weighting', 'seconds', 'tokens_per_s', 'nnz_per_s', 'peak_vram_gb', 'resumed_from',
            'checkpoints_written', 'checks', 'memory')
    store.write_receipt('moments.accumulate', products, split_sha256=split, started=t0,
                        counts={f"{r['stream']}_{r['weighting']}": r['counts'] for r in recs},
                        extra=dict(device=devname, method=METHOD, deterministic_scatter=METHOD == 'index_put',
                                   atom_dim=D, atom_map_sha256=amap_sha, threads=threads, checkpoint_every_s=every_s,
                                   accumulation_code=recs[0]['ident']['code'],
                                   scatter_module=dict(path=str(C.OO / 'sparse_atom_full_gram.py'),
                                                       sha256=sha(C.OO / 'sparse_atom_full_gram.py')),
                                   inputs={f"{r['stream']}_{r['weighting']}": r['ident']['input'] for r in recs},
                                   passes=[{k: r.get(k) for k in keys} for r in recs],
                                   normalisation='unnormalised sums; capture u = 1/(|V_p| n_i) with normaliser P, token '
                                                 'u = 1 with normaliser N; cell_sums_token under u = 1 in every pass; '
                                                 'fit = fitA + fitB (exact addition)'))

# ------------------------------------------------------------------------------------------------------------ readers
def _read_pass(store, stream, weighting, code=None):
    """One pass's products, refused when they changed or were summed by other accumulation code (the stage receipt binds
    this module and archive.py, not the reused scatter module, so this check is what stales its products)."""
    d = pass_dir(store, KIND[stream], stream, weighting)
    p = d / 'pass.json'
    require(p.exists(), f'moments: no {stream}/{weighting} pass products')
    rec = json.loads(p.read_text())
    for k, ident in rec['products'].items():
        require(same_identity(ident), f'moments: {stream}/{weighting} {k} changed or missing')
    require(rec['ident'].get('code') == (code or accumulation_code()),
            f'moments: {stream}/{weighting} was summed by other accumulation code (this module\'s accumulation, the '
            'archive readers or scripts/one_off/sparse_atom_full_gram.py changed); rerun moments --part accumulate '
            '(with --rebuild if its receipt still verifies)')
    with np.load(d / 'sums.npz') as z:
        x = {k: z[k] for k in z.files}
    x.update(rec=rec, G=np.load(d / 'gram.npy', mmap_mode='r'))
    return x


class GramView:
    """The normalised weighted Gram G_w = scale · Σ terms over the stored UNNORMALISED memmaps (fit = fitA + fitB): a
    read-only array-like whose row slices are normalised on the fly and which np.asarray materialises as dense float64
    (model.data_stats reads it so). No normalised copy is stored."""

    def __init__(self, terms, scale):
        self.terms, self.scale = list(terms), float(scale)
        self.shape, self.ndim, self.dtype = tuple(self.terms[0].shape), 2, np.dtype(np.float64)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        x = np.array(self.terms[0][key], dtype=np.float64)
        for t in self.terms[1:]:
            x += t[key]
        x *= self.scale
        return x

    def __array__(self, dtype=None, copy=None):
        out = np.empty(self.shape)
        for a in range(0, self.shape[0], 2048):
            out[a:a + 2048] = self[a:a + 2048]
        return out if dtype is None else out.astype(dtype, copy=False)


def load_moments(store, stream, weighting='capture'):
    """Normalised moments of a stream from the unnormalised pass products (fit = fitA + fitB added exactly, in that order).

    Returns dict(pi, mu_c, mu, G, n_captures, n_views, n_tokens, ...):
      pi (64,) = Σ_i w_ic; mu_c (64, D) training cell means, mu where pi_c = 0 (spec §4.1); mu (D,) = Σ_c pi_c mu_c;
      cs (64, D) = Σ_i w_ic x_ic; trace = A[||x||²] = tr G_w;
      pi_tok, mu_c_tok, mu_tok, cs_tok: the same under token weights (1/N_tokens) from the token-weighted cell sums of
      every pass (spec §3 "its own mean"; equal to the above for weighting 'token');
      G: GramView of the NORMALISED G_w = Σ_i Σ_c w_ic x_ic x_icᵀ (np.asarray gives the dense float64 matrix; row slices
      normalised on the fly), backed by G_terms (memmaps of the unnormalised Σ u x xᵀ) and G_scale = 1/normaliser, which
      the blockwise algebra here uses directly; unnormalised: the raw sums for exact further addition;
      passes: the pass identity hashes; atom_map_sha: the atom map the passes were summed with (None at full dimension).
    weighting 'capture' (w = u/P, spec §3) or 'token' (w = 1/N; selection only, R12 companion).
    """
    code = accumulation_code()
    terms = [_read_pass(store, s, weighting, code) for s in COMBINED.get(stream, (stream,))]

    def add(key):
        x = np.array(terms[0][key], copy=True)
        for t in terms[1:]:
            x += t[key]
        return x
    cs, cst, mass, sq, tokens = add('cell_sums'), add('cell_sums_token'), add('mass'), add('sq'), add('tokens')
    cnt = [t['rec']['counts'] for t in terms]
    P = sum(int(c['n_captures']) for c in cnt)
    n_tokens = int(tokens.sum())
    norm = float(P) if weighting == 'capture' else float(n_tokens)
    require(norm > 0 and n_tokens > 0, f'moments: empty stream {stream}/{weighting}')
    amaps = {t['rec']['ident'].get('atom_map_sha') for t in terms}
    require(len(amaps) == 1, f'moments: the {stream} passes were summed with different atom maps')
    pi, csn = mass / norm, cs / norm
    mu = csn.sum(0)
    obs = pi > 0
    mu_c = np.where(obs[:, None], csn / np.where(obs, pi, 1.0)[:, None], mu[None, :])
    pi_tok, cstn = tokens / float(n_tokens), cst / float(n_tokens)
    mu_tok = cstn.sum(0)
    obs_t = tokens > 0
    mu_c_tok = np.where(obs_t[:, None], cst / np.where(obs_t, tokens, 1)[:, None], mu_tok[None, :])
    return dict(stream=stream, weighting=weighting, dim=int(cs.shape[1]), pi=pi, mu_c=mu_c, mu=mu, cs=csn, observed=obs,
                pi_tok=pi_tok, mu_c_tok=mu_c_tok, mu_tok=mu_tok, cs_tok=cstn,
                trace=float(sq.sum() / norm), G=GramView([t['G'] for t in terms], 1.0 / norm),
                G_terms=[t['G'] for t in terms], G_scale=1.0 / norm, norm=norm, n_captures=P,
                n_views=sum(int(c['n_views']) for c in cnt), n_tokens=n_tokens, nnz=sum(int(c['nnz']) for c in cnt),
                unnormalised=dict(cell_sums=cs, cell_sums_token=cst, mass=mass, sq=sq, tokens=tokens),
                passes=[t['rec']['ident_sha'] for t in terms], atom_map_sha=amaps.pop())


def centred_gram(m, centring='cell', out=None, block=2048):
    """Dense float64 S = G_w − Σ_c pi_c mu_c mu_cᵀ ('cell', spec §4.2), S_tot = G_w − mu muᵀ ('global', spec §2) or G_w
    (None), built row block by row block from the memmapped Gram terms (R33; solver I8). No D×D temporary."""
    D = m['dim']
    S = np.empty((D, D)) if out is None else out
    M = m['mu_c'] if centring == 'cell' else m['mu'][None, :]
    Mp = M * (m['pi'] if centring == 'cell' else np.ones(1))[:, None]
    for a in range(0, D, block):
        b = min(D, a + block)
        blk = S[a:b]
        np.copyto(blk, m['G_terms'][0][a:b])
        for t in m['G_terms'][1:]:
            blk += t[a:b]
        blk *= m['G_scale']
        if centring is not None:
            blk -= Mp[:, a:b].T @ M
    return S


def gram_dense(m):
    """G_w as a dense float64 array (small dimensions and checks); equal to np.asarray(m['G'])."""
    return centred_gram(m, None)


def load_basis(store, name='dev_cell', H=None):
    """Leading H eigenvectors (D×H float64, descending, sign-canonical) of a stored training basis (moments.spectra)."""
    V = np.load(store.out / 'spectra' / f'eig_{name}_vectors.npy', mmap_mode='r')
    return np.array(V if H is None else V[:, :H])


def basis_provenance(store, name='dev_cell'):
    """Provenance of a stored eigenbasis for a consumer's own record: its unit receipt's identity hash and product
    identities (full sha256 recorded when written) and the sha256 of the moments.spectra receipt that lists it."""
    r = json.loads((store.out / 'spectra' / f'eig_{name}.json').read_text())
    rp = store.receipt_path('moments.spectra')
    return dict(name=name, unit_ident_sha=r['ident_sha'], passes=r['ident']['passes'], vectors=r['products']['vectors'],
                values=r['products']['values'], spectra_receipt_sha256=(sha(rp) if rp.exists() else None))

# ------------------------------------------------------------------------------------------------------------ algebra
def n_vectors(D, rungs):
    """Eigenvectors kept: all up to FULL_EIG_MAX, else the leading max(2·max rung, 1024) (every ladder and R21 block)."""
    return int(D) if D <= FULL_EIG_MAX else int(min(D, max(2 * max(rungs), 1024)))


def canonical_signs(V, chunk=512):
    """Flip each column so its largest-|entry| (first on ties) is positive: reproducible eigenvector signs."""
    for a in range(0, V.shape[1], chunk):
        blk = V[:, a:a + chunk]
        i = np.abs(blk).argmax(0)
        blk *= np.where(blk[i, np.arange(blk.shape[1])] < 0, -1.0, 1.0)
    return V


def eig_top(S, k, driver='evr'):
    """All eigenvalues (descending) and the top-k eigenvectors (descending columns, F-ordered, QR re-orthonormalised,
    sign-canonical) of the symmetric float64 S by ONE LAPACK 'evr' call for all pairs (MRRR; the 'evd' workspace overflows
    LP64 at n = 32,768: sparse_atom_exact_spectrum.py). A values call plus a top-k subset call (the earlier path)
    tridiagonalises twice and its inverse-iteration branch (DSTEBZ + DSTEIN) grows about k²n on the clustered tail:
    measured 1.6 / 1.9 / 2.1 times slower at k = n/4 for n = 2,048 / 4,096 / 8,192 (4 threads, equal residuals); peak
    memory 2n² + nk (S overwritten, all vectors Z, the top-k copy) against 2n² before. S is overwritten.
    Returns (w, V, info); info holds the pre-QR orthonormality (MRRR vectors measured 1.2e-12 at n = 8,192), the QR
    passes and the final ||VᵀV − I||_max. Accuracy against S is checked by eig_residuals (QR cannot reveal it)."""
    from scipy import linalg as sl
    n = S.shape[0]
    k = min(int(k), n)
    A = S.T if S.flags.c_contiguous else S         # symmetric: the F-ordered view is the same matrix, no copy
    w, Z = sl.eigh(A, driver=driver, overwrite_a=True, check_finite=False)
    V = np.asfortranarray(Z[:, n - k:][:, ::-1])
    del Z
    w = w[::-1].copy()
    info = dict(driver=driver, call='one evr call, all eigenpairs', pre_qr_orthonormality=ortho_err(V))
    return w, canonical_signs(orthonormalise(V, info=info)), info


def ortho_err(V):
    """||VᵀV − I||_max without an identity or absolute-value temporary."""
    G = V.T @ V
    G[np.diag_indices_from(G)] -= 1.0
    return float(max(G.max(), -G.min())) if G.size else 0.0


def orthonormalise(V, tol=1e-13, info=None):
    """Householder QR in column order with the column orientations of V kept (span of every leading prefix unchanged, so
    every ladder rung is the same subspace): restores ||VᵀV − I|| to rounding (LAPACK evr vectors carried up to 2e-11 at
    n = 4,096 on smoke data, above NUMERICS orthonormality_tol = 1e-12); a second pass only if still above tol. info (a
    dict) receives the passes and the final ||VᵀV − I||_max."""
    from scipy import linalg as sl
    for p in range(2):
        Q, R = sl.qr(V, mode='economic', check_finite=False)
        Q *= np.where(np.diag(R) < 0, -1.0, 1.0)
        V = np.asfortranarray(Q)
        err = ortho_err(V)
        if err <= tol:
            break
    if info is not None:
        info.update(qr_passes=p + 1, orthonormality=err)
    return V


def eig_residuals(m, centring, V, w, scale=None, block=ROW_BLOCK):
    """Accuracy of eigenpairs (V, w) of S ('cell': G_w − Σ_c pi_c mu_c mu_cᵀ) or S_tot ('global': G_w − mu muᵀ) against the
    operator rebuilt from the Gram terms (the solver overwrote S), streamed by row blocks, one D²k product:
    per column ||S v_j − w_j v_j|| and |v_jᵀ S v_j − w_j|; relative values divide by `scale` (|w_0| = λ_1 = ||S|| for the
    PSD S when omitted). QR re-orthonormalisation cannot reveal a defective solver result; this does (review)."""
    D, k = V.shape
    M = m['mu_c'] if centring == 'cell' else m['mu'][None, :]
    Mp = M * (m['pi'] if centring == 'cell' else np.ones(1))[:, None]
    MV = M @ V
    r2, rq = np.zeros(k), np.zeros(k)
    for a in range(0, D, block):
        b = min(D, a + block)
        Gb = np.array(m['G_terms'][0][a:b], dtype=np.float64)
        for t in m['G_terms'][1:]:
            Gb += t[a:b]
        SV = (Gb @ V) * m['G_scale'] - Mp[:, a:b].T @ MV
        rq += np.einsum('rk,rk->k', V[a:b], SV)
        SV -= V[a:b] * w[None, :]
        r2 += np.einsum('rk,rk->k', SV, SV)
    res = np.sqrt(r2)
    scale = float(abs(w[0]) if scale is None else scale)
    return dict(max_residual=float(res.max()), max_residual_rel=float(res.max() / max(scale, 1e-300)),
                argmax=int(res.argmax()), max_rayleigh_abs=float(np.abs(rq - w).max()), scale=scale,
                tolerance_rel=EIG_RESIDUAL_RTOL)


def quad_diag(terms, V, scale=1.0, block=ROW_BLOCK):
    """diag(Vᵀ G V) for G = scale·Σ terms, streaming row blocks of the memmapped Gram terms (float64)."""
    D, k = V.shape
    out = np.zeros(k)
    for a in range(0, D, block):
        b = min(D, a + block)
        Gb = np.array(terms[0][a:b], dtype=np.float64)
        for t in terms[1:]:
            Gb += t[a:b]
        out += np.einsum('rk,rk->k', V[a:b], Gb @ V)
    return out * scale


def ladder_terms(ev, V, mu_c, mu, g=None):
    """Held-out energies d_j = v_jᵀ S' v_j on an evaluation stream for both centrings (solver I2; R12):
      S'_cell = G_w − Σ_c (s_c m_cᵀ + m_c s_cᵀ) + Σ_c pi_c m_c m_cᵀ = A_ev[(x − m_c)(x − m_c)ᵀ]   (m_c training cell means)
      S'_glob = G_w − s mᵀ − m sᵀ + m mᵀ = A_ev[(x − m)(x − m)ᵀ]                                  (m training mean)
    with s_c = A_ev-weighted cell sums, s = Σ_c s_c, pi_c = evaluation cell mass (Σ pi = 1), so
      d_cell_j = g_j − 2 Σ_c (v_j·s_c)(v_j·m_c) + Σ_c pi_c (v_j·m_c)²,  d_glob_j = g_j − 2 (v_j·s)(v_j·m) + (v_j·m)².
    proj_sum = Vᵀ s is returned so that the curve of any other global centre m' stays computable from saved arrays
    (d_j = g_j − 2 (v_j·s)(v_j·m') + (v_j·m')²; the evaluation's own mean m' = s gives g_j − (v_j·s)²)."""
    if g is None:
        g = quad_diag(ev['G_terms'], V, ev['G_scale'])
    a = V.T @ ev['cs'].T
    mc = V.T @ mu_c.T
    m = V.T @ mu
    s = a.sum(1)
    return dict(g=g, proj_sum=s, cell=g - 2 * np.sum(a * mc, 1) + (mc * mc) @ ev['pi'], glob=g - 2 * s * m + m * m)


def denominators(ev, mu_c, mu, trace=None):
    """D2 = A_ev||x − mu||² (primary, R12), D3 = A_ev||x − mu_c||² (cell-centred), D_eval = A_ev||x − mu_ev||² (spec §8
    population-centred reading); mu, mu_c training means; positional-mean share 1 − D3/D2 (review §6)."""
    tr = ev['trace'] if trace is None else trace
    s = ev['cs'].sum(0)
    D2 = tr - 2 * float(mu @ s) + float(mu @ mu)
    D3 = tr - 2 * float(np.sum(mu_c * ev['cs'])) + float(ev['pi'] @ np.sum(mu_c * mu_c, 1))
    return dict(trace=tr, D2=D2, D3=D3, D_eval=tr - float(s @ s), positional_share=1 - D3 / D2)


def gram_trace(ev):
    """tr G_w from the stored Gram diagonal (consistent with quad_diag at full rank)."""
    return ev['G_scale'] * sum(float(np.trace(t)) for t in ev['G_terms'])


def ladder(ev, V, mu_c, mu, g=None):
    """Per-direction energies and the curves T(H), H = 0..K, for both centrings on one evaluation stream (g = diag(Vᵀ G_ev
    V) when already computed: it does not depend on the centres, so several centrings share one D²K product)."""
    t = ladder_terms(ev, V, mu_c, mu, g)
    den = denominators(ev, mu_c, mu, trace=gram_trace(ev))
    cum = lambda d: np.concatenate([[0.0], np.cumsum(d)])
    return dict(t, den=den, T_cell=den['D3'] - cum(t['cell']), T_glob=den['D2'] - cum(t['glob']))


def crossing(ret, target):
    """Exact crossing: smallest H (index into ret, ret[0] = H 0) whose retention reaches the target, else None."""
    i = np.flatnonzero(np.asarray(ret) >= target)
    return int(i[0]) if i.size else None


def capacity(ret, rungs, target):
    """R11: the smallest registered rung whose selection retention reaches the target (None if no computed rung does)."""
    ok = [int(r) for r in rungs if r < len(ret) and ret[r] >= target]
    return min(ok) if ok else None


def curve_summary(ret, rungs):
    """Retention at H = 0, at every computed rung and at K, with the exact crossings of TARGETS."""
    K = len(ret) - 1
    return dict(K=K, at_zero=float(ret[0]), at_K=float(ret[K]), at_rungs={str(r): float(ret[r]) for r in rungs if r <= K},
                crossings={str(t): crossing(ret, t) for t in TARGETS})


def gaussian(purpose, n):
    """n deterministic standard normals: Box-Muller on counter-based splitmix64 draws (store.stream, R51)."""
    m = (n + 1) // 2
    u = hstream(purpose, np.arange(2 * m, dtype=np.uint64)) >> np.uint64(11)
    u1 = (u[:m].astype(np.float64) + 0.5) * 2.0 ** -53
    u2 = u[m:].astype(np.float64) * 2.0 ** -53
    r = np.sqrt(-2.0 * np.log(u1))
    return np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])[:n]


def random_family(P, k, purpose):
    """Orthonormal rank-k family in the orthogonal complement of span(P) (P orthonormal): deterministic Gaussian draws,
    projected out twice and QR-orthonormalised (R21 random reference)."""
    Z = gaussian(purpose, P.shape[0] * k).reshape(P.shape[0], k)
    for _ in range(2):
        Z -= P @ (P.T @ Z)
    return np.linalg.qr(Z)[0]


def compression_reference(ev, V, mu_c, mu, lad, rungs):
    """R21 (review §6): held-out compression gain of the next eigen-block V[:, H:2H] beside a random orthonormal family of
    equal rank in the complement of V[:, :H] (any direction gains ≥ 0), and the isotropic expectation H/(D − H)·T(H).
    Reported as a compression measurement, never as reproducibility evidence."""
    D, K = V.shape
    hs = [int(h) for h in rungs if 2 * h <= K and h < D]
    if not hs:
        return []
    R = np.concatenate([random_family(np.ascontiguousarray(V[:, :h]), h, f'r21-random|H={h}') for h in hs], 1)
    dr = ladder_terms(ev, R, mu_c, mu)['cell']
    out, o, D2, T = [], 0, lad['den']['D2'], lad['T_cell']
    for h in hs:
        ge, gr = float(np.sum(lad['cell'][h:2 * h])), float(np.sum(dr[o:o + h]))
        out.append(dict(H=h, k=h, gain_eigen=ge, gain_random=gr, share_eigen_D2=ge / D2, share_random_D2=gr / D2,
                        isotropic_expected=h / (D - h) * float(T[h]), eigen_over_random=(ge / gr if gr > 0 else None),
                        min_direction_gain_random=float(dr[o:o + h].min())))
        o += h
    return out


def principal_cosines(A, B):
    """Cosines of the principal angles between span(A) and span(B) (orthonormal columns): singular values of AᵀB."""
    return np.clip(np.linalg.svd(A.T @ B, compute_uv=False), 0.0, 1.0)


def angle_table(A, B, kmax):
    """Principal cosines of the leading k = 1, 2, 4, ... subspaces (continuous measures, R22) and their summaries."""
    ks = [k for k in (2 ** np.arange(0, 20)) if k <= kmax]
    cos = {int(k): principal_cosines(A[:, :k], B[:, :k]) for k in ks}
    return cos, [dict(k=k, mean_sq_cos=float(np.mean(c * c)), min_cos=float(c.min()),
                      max_angle_deg=float(np.degrees(np.arccos(c.min())))) for k, c in cos.items()]


def spectrum_summary(w, trace=None):
    """In-sample spectrum: trace, top eigenvalues, cumulative share at k = 1, 2, 4, ... and the ranks reaching TARGETS."""
    w = np.asarray(w, np.float64)
    tr = float(np.sum(w)) if trace is None else float(trace)
    cf = np.cumsum(np.maximum(w, 0)) / tr
    ks = [int(k) for k in (2 ** np.arange(0, 20)) if k <= len(w)]
    return dict(n=int(len(w)), trace=tr, negative=int((w < 0).sum()), min=float(w.min()), top=w[:8].tolist(),
                cumulative_at={str(k): float(cf[k - 1]) for k in ks},
                ranks_at={str(t): (int(np.flatnonzero(cf >= t)[0]) + 1 if (cf >= t).any() else None) for t in TARGETS})


def national_comparator(dim, amap=None):
    """The national token-weighted PCA (config.INPUTS['national_axes'], spec §2 comparator), orthonormalised in float64
    (QR keeps nested spans), restricted to the kept atoms of a compacted generation; None if absent. Refused unless
    axes_f32.npy and the exact fit it was cut from (rayleigh.npz, named by contract.json) hash to the sha256 values their
    contract recorded (and the fit's complete.json result_sha256 when present); the hashes go into the spectra receipt."""
    base = Path(C.INPUTS['national_axes'])
    ap, cp = base / 'axes_f32.npy', base / 'contract.json'
    if not (ap.exists() and cp.exists()):
        return None
    contract = json.loads(cp.read_text())
    fitp = Path(contract.get('fit') or '')
    a_sha, f_sha = sha(ap), (sha(fitp) if fitp.is_file() else None)
    require(contract.get('axes_sha256') == a_sha, f'national comparator: {ap} (sha256 {a_sha[:12]}) differs from the '
                                                  f'axes_sha256 its contract recorded ({str(contract.get("axes_sha256"))[:12]})')
    require(f_sha is not None and contract.get('fit_sha256') == f_sha,
            f'national comparator: the fit {fitp} is absent or differs from the fit_sha256 its contract recorded')
    done = json.loads((fitp.parent / 'complete.json').read_text()) if (fitp.parent / 'complete.json').exists() else {}
    require(done.get('result_sha256') in (None, f_sha), f'national comparator: {fitp} differs from its complete.json')
    A = np.load(ap)
    with np.load(fitp) as z:
        w = np.asarray(z['eigenvalues'], np.float64)
        L = np.asarray(z['atom_loadings'], np.float64)
    agree = float(np.min(np.abs(np.einsum('ij,ij->j', A.astype(np.float64), L))))
    N = A.astype(np.float64)
    restricted = amap is not None and dim != N.shape[0]
    if restricted:
        keep = np.flatnonzero(amap >= 0)
        R = np.zeros((dim, N.shape[1]))
        R[amap[keep]] = N[keep]
        N = R
    Q = np.linalg.qr(N)[0]
    Q *= np.where(np.einsum('ij,ij->j', Q, N) < 0, -1.0, 1.0)
    desc = dict(path=str(ap), sha256=a_sha, shape=list(A.shape), dtype=str(A.dtype), contract=str(cp),
                contract_sha256=sha(cp), axes_sha256_recorded=contract.get('axes_sha256'), fit=str(fitp),
                fit_sha256=f_sha, fit_sha256_recorded=contract.get('fit_sha256'),
                fit_complete_result_sha256=done.get('result_sha256'),
                checks=dict(axes_match_contract=True, fit_matches_contract=True,
                            fit_matches_complete=done.get('result_sha256') == f_sha if done else None),
                method=done.get('method'),
                tokens=done.get('nonzero_tokens'), trace=done.get('full_atom_trace'), ranks_at=done.get('ranks_at'),
                columns_vs_fit_loadings_min_abs_cos=agree, restricted_to_compact_atoms=bool(restricted),
                what='top-1024 eigenvectors of the national token-weighted, globally centred atom covariance '
                     'C = (G − n mu muᵀ)/(n − 1) over all retained tokens of the corpus (all partitions; exact evr on '
                     'the one-pass float64 Gram, full_exact/rayleigh.npz), stored float32 by sparse_atom_token_scores',
                orthonormalised='float64 QR in column order (nested spans kept), signs aligned with the stored axes')
    return dict(Q=Q, values=w, desc=desc)

# ------------------------------------------------------------------------------------------------------------ spectra
def eig_code():
    """Identity of the code that defines a stored eigenbasis: S from the Gram terms, the solver, QR, signs and the
    accuracy check (code_closure over this module)."""
    return hashlib.sha256(code_closure((centred_gram, eig_top, eig_residuals), (sys.modules[__name__],)).encode()).hexdigest()


def eig_unit(store, out, name, m, centring, K, rebuild=False):
    """One resumable unit of moments.spectra (INTERFACES: per-unit receipts, re-verified on resume; the three
    eigendecompositions dominate the stage): S ('cell') or S_tot ('global') of a stream, its eigenpairs checked against
    the operator rebuilt from the Gram terms (refused above EIG_RESIDUAL_RTOL), written as eig_<name>_values.npy (all D
    eigenvalues, descending), eig_<name>_vectors.npy (the leading K) and the unit receipt eig_<name>.json (moments pass
    identities, K, eigen code, numpy / scipy versions, products with full sha256). A unit whose identity matches and whose
    products deep-verify is reused; rebuild discards it. Returns (w, V, info)."""
    import scipy
    D = int(m['dim'])
    vp, ep, rp = out / f'eig_{name}_values.npy', out / f'eig_{name}_vectors.npy', out / f'eig_{name}.json'
    ident = dict(name=name, stream=m['stream'], weighting=m['weighting'], centring=centring, dim=D, K=int(K),
                 passes=m['passes'], code=eig_code(), numpy=np.__version__, scipy=scipy.__version__)
    isha = digest(ident)
    if rebuild:
        rp.unlink(missing_ok=True)
    if rp.exists():
        r = json.loads(rp.read_text())
        if r.get('ident_sha') == isha and all(same_identity(r['products'][k], deep=True) for k in ('values', 'vectors')):
            w, V = np.load(vp), np.load(ep)
            require(w.shape == (D,) and V.shape == (D, int(K)), f'{rp}: stored eigenbasis has the wrong shape')
            log('moments.spectra', f'{name}: verified eigendecomposition reused')
            return w, V, dict(r['info'], reused=True)
        log('moments.spectra', f'{name}: existing eigendecomposition not reusable; recomputing')
        rp.unlink()
    store.require_space('out', 8 * D * (int(K) + 2))                     # eigenvalues + leading eigenvectors
    t = time.time()
    S = centred_gram(m, centring)
    tr = float(np.trace(S))
    w, V, sol = eig_top(S, K)
    del S
    acc = eig_residuals(m, centring, V, w[:V.shape[1]], scale=float(np.abs(w).max()))
    require(acc['max_residual_rel'] <= EIG_RESIDUAL_RTOL,
            f'{name}: eigenvectors inaccurate: max ||S v − λ v|| / λ_1 = {acc["max_residual_rel"]:.3e} > {EIG_RESIDUAL_RTOL}')
    atomic_npy(vp, w); atomic_npy(ep, V)
    info = dict(stream=m['stream'], centring=centring, trace=tr, eig_sum=float(w.sum()), k_vectors=int(K),
                seconds=time.time() - t, orthonormality=sol['orthonormality'], solver=sol, accuracy=acc,
                spectrum=spectrum_summary(w, tr), reused=False)
    atomic_json(rp, dict(ident=ident, ident_sha=isha, products=dict(values=fast_identity(vp), vectors=fast_identity(ep)),
                         info=info))
    log('moments.spectra', f'{name}: eigh {info["seconds"]:.1f} s, trace {tr:.6g}, K {K}, residual/λ1 '
                           f'{acc["max_residual_rel"]:.2e}, orthonormality {sol["orthonormality"]:.2e}')
    return w, V, info


def curve_set(ladders, basis, cent, recon):
    """The CURVES of one ladder title (retention 1 − T/den for H = 0..K) with a label per curve: weights, centres,
    reconstruction, denominator. The cell-centred companions (D3) always use the cell-centred reconstruction of the same
    basis, so a globally centred control never divides its global residual by the cell-centred denominator (review)."""
    curves, labels = {}, {}
    for name, var, rec, den in CURVES:
        r = recon if rec == 'recon' else rec
        L = ladders[(basis, var)]
        curves[name] = 1 - L[f'T_{r}'] / L['den'][den]
        labels[name] = dict(variant=var, weights_and_centres=VARIANT_TEXT[var].format(cent=cent),
                            reconstruction=RECON_TEXT[r], denominator=f'{den}: {DEN_TEXT[den]}')
    return curves, labels


def spectra(store, national='load', rebuild=False):
    """Eigendecompositions (resumable units), ladders, capacity, comparisons and the compression reference (stage body of
    moments.spectra; testable without the receipt chain). national: 'load', None, or a national_comparator dict.

    Ladder variants per basis (R12; spec §3, §8): 'capture' (capture weights, training capture-weighted centres: the
    primary), 'token' (token weights, the same centres), 'token_own' (token weights, training token-weighted centres:
    spec §3 "its own mean") and 'token_eval' (token weights, the evaluation stream's own token-weighted mean), all on the
    selection stream from one diag(Vᵀ G V) per weighting."""
    gen = store.gen
    fit, dev = load_moments(store, 'fit'), load_moments(store, 'dev')
    sel, tok = load_moments(store, 'selection'), load_moments(store, 'selection', 'token')
    D = fit['dim']
    K = n_vectors(D, gen.H_rungs)
    rungs = [int(h) for h in gen.H_rungs]
    out = store.path('out', 'spectra', 'spectra.json').parent
    centres = dict(fit=(fit['mu_c'], fit['mu']), dev=(dev['mu_c'], dev['mu']),
                   fit_tok=(fit['mu_c_tok'], fit['mu_tok']), dev_tok=(dev['mu_c_tok'], dev['mu_tok']))
    moms = dict(fit=fit, dev=dev)
    products, bases, eig = [], {}, {}
    if national == 'load':
        amap, amap_sha = atom_map(store)
        require(amap_sha == fit['atom_map_sha'], f'moments.spectra: the atom map ({amap_sha}) is not the one the fit '
                                                 f'passes were summed with ({fit["atom_map_sha"]})')
        nat = national_comparator(D, amap)
    else:
        nat = national
    steps = len(BASES) + 2 * (3 + (nat is not None)) + 2
    with store.progress('moments.spectra', total=steps, unit='steps', checkpoint=str(out),
                        dependency='moments.accumulate') as pg:
        for name, stream, centring in BASES:
            m = moms[stream]
            w, V, info = eig_unit(store, out, name, m, centring, K, rebuild=rebuild)
            products += [out / f'eig_{name}_values.npy', out / f'eig_{name}_vectors.npy', out / f'eig_{name}.json']
            bases[name] = V
            tr, tr_tot = info['trace'], m['trace'] - float(m['mu'] @ m['mu'])
            eig[name] = dict(info, in_sample_retention_D2_at=({str(h): float(1 - (tr - w[:h].sum()) / tr_tot)
                                                                for h in rungs if h <= D} if centring == 'cell' else None))
            pg.update(add=1, force=True, step=f'eig {name}', reused=info['reused'], rss=rss_gb())
        ladders, lad_arrays = {}, {}
        specs = [('fit_cell', 'fit'), ('dev_cell', 'dev'), ('fit_global', 'fit')] + ([('national', 'fit')] if nat else [])
        for basis, cent in specs:
            V = nat['Q'] if basis == 'national' else bases[basis]
            for wname, ev in (('capture', sel), ('token', tok)):
                g = quad_diag(ev['G_terms'], V, ev['G_scale'])
                variants = [(wname, centres[cent])]
                if wname == 'token':
                    variants += [('token_own', centres[f'{cent}_tok']), ('token_eval', (ev['mu_c'], ev['mu']))]
                for var, (mc, m_) in variants:
                    L = ladders[(basis, var)] = ladder(ev, V, mc, m_, g=g)
                    for key in ('cell', 'glob', 'T_cell', 'T_glob'):
                        lad_arrays[f'{basis}__{var}__{key}'] = L[key]
                lad_arrays[f'{basis}__{wname}__g'] = g
                lad_arrays[f'{basis}__{wname}__proj_sum'] = ladders[(basis, wname)]['proj_sum']
                pg.update(add=1, force=True, step=f'ladder {basis}/{wname}')
        summary = {}
        for title, basis, cent, recon in (('production', 'fit_cell', 'fit', 'cell'), ('development', 'dev_cell', 'dev', 'cell'),
                                          ('fit_global_control', 'fit_global', 'fit', 'glob'),
                                          ('national_control', 'national', 'fit', 'glob')):
            if (basis, 'capture') not in ladders:
                continue
            curves, labels = curve_set(ladders, basis, cent, recon)
            for k_, r_ in curves.items():
                lad_arrays[f'{title}__{k_}'] = r_
            prim, c = curves['primary_capture_D2'], ladders[(basis, 'capture')]
            summary[title] = dict(
                basis=basis, centres=cent, reconstruction=RECON_TEXT[recon],
                denominators=dict(capture=c['den'], token_own_mean=ladders[(basis, 'token_own')]['den'],
                                  token_capture_centres=ladders[(basis, 'token')]['den'],
                                  token_eval_mean=ladders[(basis, 'token_eval')]['den']),
                curves={k_: curve_summary(r_, rungs) for k_, r_ in curves.items()}, curve_labels=labels,
                H_cov=capacity(prim, rungs, C.CONTRACT['fidelity_target']['value']),
                H_cov_sensitivity=capacity(prim, rungs, C.CONTRACT['fidelity_sensitivity']['value']),
                crossing_target=crossing(prim, C.CONTRACT['fidelity_target']['value']),
                crossing_sensitivity=crossing(prim, C.CONTRACT['fidelity_sensitivity']['value']),
                trace_check=dict(gram=c['den']['trace'], sq=sel['trace'],
                                 rel=abs(c['den']['trace'] - sel['trace']) / max(abs(sel['trace']), 1e-300)))
        prod = ladders[('fit_cell', 'capture')]
        r21 = compression_reference(sel, bases['fit_cell'], *centres['fit'], prod, rungs)
        pg.update(add=1, force=True, step='compression reference')
        angle_arrays, angles = {}, {}
        pairs = [('fit_cell', 'fit_global'), ('fit_cell', 'dev_cell')] + ([('fit_cell', 'national'), ('fit_global', 'national')]
                                                                           if nat else [])
        for a, b in pairs:
            A, B = bases[a], (nat['Q'] if b == 'national' else bases[b])
            cos, tab = angle_table(A, B, min(A.shape[1], B.shape[1], 1024))
            angles[f'{a}__{b}'] = tab
            for k_, c_ in cos.items():
                angle_arrays[f'{a}__{b}__k{k_}'] = c_
        pg.update(add=1, force=True, step='angles')
        side = {n: eig[n]['spectrum'] for n in eig}
        if nat and nat['values'] is not None:
            side['national_token_weighted'] = spectrum_summary(nat['values'])
        lp, ap_ = out / 'ladders.npz', out / 'angles.npz'
        atomic_npz(lp, **lad_arrays); atomic_npz(ap_, **angle_arrays)
        if nat and nat['values'] is not None:
            atomic_npy(out / 'national_eigenvalues.npy', nat['values'])
            products.append(out / 'national_eigenvalues.npy')
        res = dict(generation=gen.name, dim=D, k_vectors=K, rungs=rungs,
                   fidelity_target=C.CONTRACT['fidelity_target'], fidelity_sensitivity=C.CONTRACT['fidelity_sensitivity'],
                   reading=dict(R11=C.READINGS['R11_capacity_rung'], R12=C.READINGS['R12_coverage_denominator'],
                                R21=C.READINGS['R21_rule6_clause'], R33=C.READINGS['R33_two_pcas']),
                   streams={s: dict(n_captures=m_['n_captures'], n_views=m_['n_views'], n_tokens=m_['n_tokens'],
                                    nnz=m_['nnz'], observed_cells=int(m_['observed'].sum()), passes=m_['passes'])
                            for s, m_ in (('fit', fit), ('dev', dev), ('selection', sel), ('selection_token', tok))},
                   eigendecompositions=eig, ladders=summary, compression_reference=r21, principal_angles=angles,
                   spectra_side_by_side=side, national=(nat['desc'] if nat else None),
                   labels=dict(production='fit basis, fit means, evaluated on selection (R11 ladder)',
                               development='development-sample basis and means, evaluated on selection',
                               fit_global_control='capture-weighted globally centred PCA (S_tot), matched control of '
                                                  'the national token-weighted PCA (spec §2; R33)',
                               national_control='national token-weighted PCA axes with fit means (comparator only)',
                               token_companions='token-weighted coverage under three centrings: token_D2 / token_D3 '
                                                'with the training token-weighted means (spec §3 "its own mean", the '
                                                'literal reading), token_capture_centres_* with the primary\'s capture-'
                                                'weighted centres, token_eval_mean with the selection\'s own token-'
                                                'weighted mean (spec §8 population-centred); the choice is open to the '
                                                'specification author',
                               capture_eval_mean='computable from ladders.npz: d_j = <basis>__capture__g − '
                                                 '(<basis>__capture__proj_sum)², denominator denominators.capture.D_eval',
                               compression_reference='R21: compression measurement, not reproducibility evidence'),
                   memory=rss_gb())
        sp = out / 'spectra.json'
        atomic_json(sp, res)
        products += [lp, ap_, sp]
    prim = summary['production']
    counts = dict(dim=D, k_vectors=K, H_cov=prim['H_cov'], H_cov_sensitivity=prim['H_cov_sensitivity'],
                  crossing_target=prim['crossing_target'], crossing_sensitivity=prim['crossing_sensitivity'],
                  positional_share=prim['denominators']['capture']['positional_share'],
                  token_positional_share=prim['denominators']['token_own_mean']['positional_share'],
                  selection_captures=sel['n_captures'], selection_tokens=sel['n_tokens'])
    nat_id = None if not nat else {k: nat['desc'].get(k) for k in ('path', 'sha256', 'contract', 'contract_sha256', 'fit',
                                                                   'fit_sha256', 'checks')}
    return dict(products=products, counts=counts,
                extra=dict(summary=res['ladders']['production'], national=nat_id,
                           eigendecompositions={n: dict(reused=e['reused'], seconds=e['seconds'], accuracy=e['accuracy'],
                                                        solver=e['solver']) for n, e in eig.items()},
                           memory=rss_gb()), result=res)


def run_spectra(store, args):
    """Stage moments.spectra (CPU float64; BLAS threads capped by --threads): eigendecompositions of S_fit, S_tot_fit and
    S_dev (resumable units; --rebuild discards them); production and development PCA ladders on selection under the three
    R12 denominators; H_cov at the fidelity target and its sensitivity; capture-weighted controls against the national
    token-weighted PCA (its files sha256-checked against their contract); R21 reference."""
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    store.verify('moments.accumulate')
    split = (store.read_receipt('partitions') or {}).get('split_sha256')
    n = int(getattr(args, 'threads', None) or C.NUMERICS['cpu_threads'])
    with threadpool_limits(n):
        r = spectra(store, rebuild=bool(getattr(args, 'rebuild', False)))
    store.write_receipt('moments.spectra', r['products'], counts=r['counts'], split_sha256=split, started=t0,
                        extra=dict(r['extra'], threads=n))
    log('moments.spectra', f"H_cov {r['counts']['H_cov']} (exact crossing {r['counts']['crossing_target']}), "
                           f"90 % rung {r['counts']['H_cov_sensitivity']}, positional share "
                           f"{r['counts']['positional_share']:.4f}")
    return r

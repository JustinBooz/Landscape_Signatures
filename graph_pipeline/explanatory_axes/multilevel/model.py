"""Fitting engine of the multilevel landscape-axes model (generation mlaxes_20261002): torch, float64 algebra, any device.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §1 (governs wherever documents conflict); "spec"
v2/multilevel_axis_model_design_20261001.md §4, §5, §8; "review" v2/multilevel_axis_plan_review_20261002.md; "contract"
v2/multilevel_axis_implementation_20261002.md (readings R25-R28, R34, R52, R55, R60, R68, R69 of config.READINGS); "solver"
design_notes_20261002/solver_engine_review.md (Part 1 a1-a9, I1-I15; Part 2 sections 2.0-2.8); "ids"
design_notes_20261002/identity_partition_selection_design.md §3 (metrics T, S, G and their stored per-view inputs).

Notation (solver): x~_ic = x_ic - mu_c, y_ic = W^T x~_ic, S = A[x~ x~^T], n_i = |E_i|, p~_i = mean_E x~_ic, s_i the per-view
shrink (kappa_i = 64/n_i), d_i = 1 + s_i lambda_a, Bbar_i and C_B,i the means over E_i of B_c and B_c^T B_c,
Lambda = diag(lambda_a I_H, lambda_q I_Q), omega_i the view mass, w_ic = omega_i / n_i, delta_i = 1 for a usable recorded
coordinate, h_i = mean_E A_c^T y_ic, M_i = mean_E A_c^T A_c, t_i = mean_E ||y_ic||^2, L_i(v) = t_i - 2 h_i^T v + v^T M_i v.
The criterion (amendment §1.1) is
    J = T + alpha (F_visual + beta F_geo),   T = A[||x~ - W W^T x~||^2],
    F_visual = C[L_i(theta_i) + s_i theta_i^T Lambda theta_i] + lambda_B R(B),   theta_i = (M_i + s_i Lambda)^-1 h_i,
    F_geo = C[delta_i L_i(f(s_i))] + lambda_f sum_b ||U_b||^2,
with the scene coefficients theta_i always from the visual solve (no query GPS, no head prediction) and the geographic data
weight exactly omega_i delta_i.

This module is the VISUAL engine: the exact view solve, the statistics, updates and closed forms of T + alpha F_visual
(beta = 0), rotations, mask diagnostics, the evaluation losses, and the token-level reference of the whole amended J
(objective_direct). The geographic term (statistics and derivatives of F_geo, head solves, the joint W and B updates
against J) lives in joint.py, geo_heads.py and geo_local.py, which import this module. The superseded kappa-profiled
coupling (head terms of Set B and of the objective, the head step, the geographic Q = 0 eigenproblem, head predictions
inside the training view solve) is removed (amendment §1.2). A state may carry a head model (State.heads); nothing here
reads it except objective_direct and f_of (the references) and the bookkeeping that keeps a carried model consistent
(insert_columns, rotate_a, copy, state_dict). At alpha = 0, W is the PCA of S and F_visual is fitted conditionally (spec
§4.2): steps on B are accepted on F, steps on W on J. Precision: float64 for accumulators, objective terms, D x D / D x H
algebra and Schur solves; the `gemm` dtype (float32 by default, NUMERICS token_dtype) for token values and batch GEMMs.
"""
from __future__ import annotations
import hashlib
import importlib
import math
import os
import warnings
import weakref
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path

import numpy as np
import torch

from . import config as C

F64 = torch.float64
GEMM = torch.float32 if C.NUMERICS['token_dtype'] == 'float32' else torch.float64
CELLS = C.CELLS
KAPPA = float(C.CONTRACT['kappa_numerator']['value'])
NZ_CHUNK = 1 << 22            # nonzeros per scalar gather/scatter chunk (memory bound only)
ELEM_CHUNK = 1 << 25          # nonzeros x width per vector gather/scatter chunk (128 MB at float32)
TOK_CHUNK = 1 << 15           # tokens per per-token projection chunk (T evaluation)
ROW_BLOCK = int(C.NUMERICS['row_block'])   # rows per block when a D x D operand is assembled, added or accumulated
ORTHO_TOL = float(C.NUMERICS['orthonormality_tol'])
CONSTRAINT_TOL = float(C.NUMERICS['constraint_tol'])
# Engineering tolerances of the consistency guards (never estimands): a pass and the fixed arrays it is combined with must
# describe one stream. Float64 sums of one stream agree to ~1e-15 relative; float32 batch GEMMs (S_b, pooled projections)
# to ~1e-6; a wrong stream, weighting, shrink rule or mean differs by orders of magnitude more (tests/test_model.py).
STREAM_RTOL = float(C.NUMERICS['stream_rtol'])   # float64 stream sums of a pass against its fixed arrays
SB_RTOL = dict(C.NUMERICS['sb_rtol'])          # tr(W^T S_b W) at the pass basis vs the pass's own sum
                                                                 # (tf32: float32 matmul precision lowered by the caller)
RISE_TOL = float(C.READINGS['R61_stall_alpha0']['value']['rise_tol'])   # stall rule (R61): a larger relative rise is a change
SIGN_RULE = C.CONTRACT['sign_rule']['value']
if SIGN_RULE != 'largest_abs_field_loading_positive':
    raise NotImplementedError(f'sign rule {SIGN_RULE!r} is not implemented by model.sign_fix')


# ============================================================================================================ batches
@dataclass
class TB:
    """Torch view batch with the fields of archive.to_torch's TorchBatch (INTERFACES): idx int64, val float32 (unit
    tokens), tok_view int64, tok_cell int64, indptr int64, omega float64 (view mass), n_cells float64 (|E_i|), bits int64
    (usable bits, bit c = cell c), coords float64 (V, 2) or None. Tokens are view-major; only usable cells are present."""
    idx: torch.Tensor
    val: torch.Tensor
    tok_view: torch.Tensor
    tok_cell: torch.Tensor
    indptr: torch.Tensor
    omega: torch.Tensor
    n_cells: torch.Tensor
    bits: torch.Tensor
    coords: torch.Tensor | None = None
    _nz: torch.Tensor | None = field(default=None, repr=False)

    @property
    def V(self):
        return int(self.omega.shape[0])

    @property
    def T(self):
        return int(self.tok_view.shape[0])

    @property
    def device(self):
        return self.val.device

    def nz_tok(self):
        """Token index of every nonzero (cached)."""
        if self._nz is None:
            self._nz = torch.repeat_interleave(torch.arange(self.T, device=self.device), self.indptr[1:] - self.indptr[:-1])
        return self._nz


_DT = dict(idx=torch.int64, val=torch.float32, tok_view=torch.int64, tok_cell=torch.int64, indptr=torch.int64,
           omega=F64, n_cells=F64, bits=torch.int64)


def as_torch(batch, device=None):
    """schema.ViewBatch (numpy) or any TorchBatch-like object -> TB on `device` (uint64 bits viewed as int64); the batch
    contract is checked on every conversion (check_batch)."""
    if isinstance(getattr(batch, 'val', None), torch.Tensor):
        dev = batch.val.device if device is None else torch.device(device)
        kw = {k: getattr(batch, k).to(dev, dt) for k, dt in _DT.items()}
        c = getattr(batch, 'coords', None)
        out = TB(**kw, coords=None if c is None else c.to(dev, F64))
        nz = batch._nz if isinstance(batch, TB) else getattr(batch, 'tok_of_nnz', None)   # archive.TorchBatch carries it
        if isinstance(nz, torch.Tensor) and nz.device == out.device:
            out._nz = nz.to(torch.int64)
        return check_batch(out)
    dev = torch.device('cpu' if device is None else device)

    def t(x, dt):
        return torch.as_tensor(np.ascontiguousarray(x)).to(dev, dt)

    bits = torch.as_tensor(np.ascontiguousarray(np.asarray(batch.bits, dtype=np.uint64)).view(np.int64)).to(dev)
    c = getattr(batch, 'coords', None)
    return check_batch(TB(idx=t(batch.idx, torch.int64), val=t(batch.val, torch.float32),
                          tok_view=t(batch.tok_view, torch.int64), tok_cell=t(batch.tok_cell, torch.int64),
                          indptr=t(batch.indptr, torch.int64), omega=t(batch.omega, F64), n_cells=t(batch.n_cells, F64),
                          bits=bits, coords=None if c is None else t(c, F64)))


def check_batch(tb):
    """The batch contract the engine relies on (spec §3: "Masked cells are absent, not zero-valued observations"): one token
    per usable cell, |E_i| = n_cells tokens per view, every token at a cell whose usable bit is set, and a consistent CSR
    layout. A token at a masked cell, a duplicated cell or a count that disagrees with the bits is refused (ValueError)
    whatever the reader: ViewBatch.check compares counts only, and the footprint matrices are taken from the token cells."""
    V, T = tb.V, tb.T
    dev = tb.device
    if tb.indptr.shape[0] != T + 1 or int(tb.indptr[0]) != 0 or int(tb.indptr[-1]) != tb.idx.shape[0] \
            or tb.val.shape[0] != tb.idx.shape[0]:
        raise ValueError('batch CSR layout is inconsistent (indptr, idx, val)')
    if T and (int(tb.tok_view.min()) < 0 or int(tb.tok_view.max()) >= V or int(tb.tok_cell.min()) < 0
              or int(tb.tok_cell.max()) >= CELLS):
        raise ValueError('token view or cell index out of range')
    occ = torch.zeros(V, CELLS, dtype=torch.int64, device=dev)
    occ.index_put_((tb.tok_view, tb.tok_cell), torch.ones(T, dtype=torch.int64, device=dev), accumulate=True)
    if not torch.equal(occ, (tb.bits[:, None] >> _shifts(dev)) & 1):
        bad = (occ != ((tb.bits[:, None] >> _shifts(dev)) & 1)).any(1).nonzero().flatten()[:5].tolist()
        raise ValueError(f'tokens and usable bits disagree (a token at a masked cell or a duplicated cell) in views {bad}')
    if not torch.equal(occ.sum(1).to(F64), tb.n_cells):
        raise ValueError('n_cells differs from the number of tokens of a view')
    return tb


def shrink_of(shrink, tb):
    """Per-view multiplier s_i of Lambda in the view solve (spec §4.2, amendment §1.1: kappa_i = 64/|E_i|). Accepts 'kappa',
    a number, a callable(tb) -> (V,), or a (V,) array (single-batch calls only)."""
    if shrink is None or (isinstance(shrink, str) and shrink == 'kappa'):
        return KAPPA / tb.n_cells
    s = shrink(tb) if callable(shrink) else shrink
    if isinstance(s, (int, float)):
        return torch.full((tb.V,), float(s), dtype=F64, device=tb.device)
    s = torch.as_tensor(s).to(tb.device, F64)
    if s.shape != (tb.V,):
        raise ValueError(f'shrink must be per view ({tb.V},), got {tuple(s.shape)}')
    return s


def shrink_identity(shrink):
    """Identity of a shrink rule, recorded with S_b (which depends on it through d_i = 1 + s_i lambda_a) and compared
    with every pass that uses that S_b: 'kappa' (literal 64/|E_i|), 'const:<value>', a callable's `identity` attribute (else
    its module.qualname), or 'array:<sha256 prefix>' of a per-view array."""
    if shrink is None or (isinstance(shrink, str) and shrink == 'kappa'):
        return 'kappa'
    if isinstance(shrink, str):
        raise ValueError(f'unknown shrink rule {shrink!r}')
    if isinstance(shrink, (int, float)):
        return f'const:{float(shrink)!r}'
    if callable(shrink):
        ident = getattr(shrink, 'identity', None)
        if ident is not None:
            return str(ident)
        return f'callable:{getattr(shrink, "__module__", "?")}.{getattr(shrink, "__qualname__", type(shrink).__name__)}'
    a = np.ascontiguousarray(torch.as_tensor(shrink).detach().to('cpu', F64).numpy())
    return 'array:' + hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _batch_iter(batches):
    """One pass over a batch source: a callable returning an iterable (called afresh), or an iterable."""
    return batches() if callable(batches) else batches


def _reiterable(batches, what):
    """A batch source for a computation that passes over the data more than once: a callable is called afresh per pass, a
    list (or any re-iterable container) is iterated again; a one-shot iterator or generator is refused (its second pass
    would be empty and its statistics silently zero)."""
    if callable(batches):
        return batches
    if iter(batches) is batches:
        raise TypeError(f'{what} passes over the batches more than once: give a list or a callable returning a fresh '
                        f'iterator, not a one-shot iterator or generator')
    return lambda: batches


def subset_tokens(tb, keep):
    """Token subset of a batch (S task context / query split): keeps the selected tokens, recomputes |E_i| and the bits,
    drops views left without tokens. Returns (TB, index of the kept views in the original batch)."""
    keep = keep.to(torch.bool)
    tv = tb.tok_view[keep]
    cnt = torch.bincount(tv, minlength=tb.V)
    has = cnt > 0
    vid = has.nonzero().flatten()
    remap = torch.cumsum(has.to(torch.int64), 0) - 1
    kz = keep[tb.nz_tok()]
    nnz_t = (tb.indptr[1:] - tb.indptr[:-1])[keep]
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64, device=tb.device), torch.cumsum(nnz_t, 0)])
    tc = tb.tok_cell[keep]
    nv = remap[tv]
    bits = torch.zeros(len(vid), dtype=torch.int64, device=tb.device).index_add_(0, nv, torch.ones_like(tc) << tc)
    return TB(idx=tb.idx[kz], val=tb.val[kz], tok_view=nv, tok_cell=tc, indptr=indptr, omega=tb.omega[vid],
              n_cells=cnt[vid].to(F64), bits=bits, coords=None if tb.coords is None else tb.coords[vid]), vid


# ------------------------------------------------------------------------------------------------------------ token ops
def _nz_slices(tb):
    nnz = int(tb.idx.shape[0])
    for a in range(0, nnz, NZ_CHUNK):
        yield slice(a, min(nnz, a + NZ_CHUNK))


def _vsum(tb, x):
    """Per-view sums of per-token rows."""
    out = torch.zeros((tb.V,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
    return out.index_add_(0, tb.tok_view, x)


def pooled(tb, D, dtype=None):
    """(V, D) pooled view vectors p_i = mean_E x_ic (no centring; densified per batch; solver 2.3)."""
    dtype = dtype or GEMM
    nz = tb.nz_tok()
    out = torch.zeros(tb.V * D, dtype=dtype, device=tb.device)
    inv_n = 1.0 / tb.n_cells
    for sl in _nz_slices(tb):
        v = tb.tok_view[nz[sl]]
        out.index_add_(0, v * D + tb.idx[sl], (tb.val[sl].to(F64) * inv_n[v]).to(dtype))
    return out.view(tb.V, D)


def _tok_dots(tb, table, dtype, cell=True, t0=0, t1=None):
    """(T, k) per-token dots sum_j val_j table[c_t, idx_j, :] with per-cell tables (64, D, k) (cell=True), or table[idx_j]
    with one (D, k) table; tokens t0..t1 only (solver 2.3: Q columns per token, never H in fitting)."""
    t1 = tb.T if t1 is None else t1
    k = table.shape[-1]
    D = table.shape[-2]
    flat = table.reshape(-1, k).to(dtype)
    out = torch.zeros(t1 - t0, k, dtype=dtype, device=tb.device)
    a, b = int(tb.indptr[t0]), int(tb.indptr[t1])
    nz = tb.nz_tok()
    step = max(1, ELEM_CHUNK // max(1, k))
    for s in range(a, b, step):
        sl = slice(s, min(b, s + step))
        t = nz[sl]
        rows = tb.tok_cell[t] * D + tb.idx[sl] if cell else tb.idx[sl]
        out.index_add_(0, t - t0, flat[rows] * tb.val[sl, None].to(dtype))
    return out


def _tok_scatter(tb, coef, out):
    """out[c_t, idx_j, :] += val_j coef_t (float64; transpose of _tok_dots)."""
    nz = tb.nz_tok()
    L, D, k = out.shape
    flat = out.view(L * D, k)
    nnz = int(tb.idx.shape[0])
    step = max(1, ELEM_CHUNK // max(1, k))
    for s in range(0, nnz, step):
        sl = slice(s, min(nnz, s + step))
        t = nz[sl]
        flat.index_add_(0, tb.tok_cell[t] * D + tb.idx[sl], coef[t] * tb.val[sl, None].to(F64))
    return out


def _tok_sq(tb):
    """(T,) ||x_t||^2 accumulated from the stored values (not assumed 1)."""
    return torch.zeros(tb.T, dtype=F64, device=tb.device).index_add_(0, tb.nz_tok(), tb.val.to(F64) ** 2)


def _tok_rowdot(tb, rows):
    """(T,) x_t . rows[c_t] for per-cell rows (64, D) float64."""
    nz = tb.nz_tok()
    D = rows.shape[1]
    flat = rows.reshape(-1)
    out = torch.zeros(tb.T, dtype=F64, device=tb.device)
    for sl in _nz_slices(tb):
        t = nz[sl]
        out.index_add_(0, t, flat[tb.tok_cell[t] * D + tb.idx[sl]] * tb.val[sl].to(F64))
    return out


STREAM_COUNTS = ('views', 'tokens', 'nnz')


def stream_fingerprint():
    """Empty fingerprint of a stream: counts of views, tokens and nonzeros, mass = sum omega_i, sq = sum w_ic ||x_ic||^2
    (= A[||x||^2], the moments' trace) and, when the means are known, trS = sum w_ic ||x_ic - mu_c||^2 (= tr S)."""
    return dict(views=0, tokens=0, nnz=0, mass=0.0, sq=0.0)


def fingerprint_add(fp, tb, mu_c=None):
    """Add one batch to a stream fingerprint (float64 sums)."""
    w = (tb.omega / tb.n_cells)[tb.tok_view]
    xx = _tok_sq(tb)
    fp['views'] += tb.V
    fp['tokens'] += tb.T
    fp['nnz'] += int(tb.idx.shape[0])
    fp['mass'] += float(tb.omega.sum())
    fp['sq'] += float((w * xx).sum())
    if mu_c is not None:
        xt2 = xx - 2.0 * _tok_rowdot(tb, mu_c) + (mu_c ** 2).sum(1)[tb.tok_cell]
        fp['trS'] = fp.get('trS', 0.0) + float((w * xt2).sum())
    return fp


def check_stream(fp, ref, what, rtol=STREAM_RTOL):
    """Refuse (ValueError) unless a pass's fingerprint equals a reference on every key the reference records: counts
    exactly, float64 sums to rtol (relative). A pass and the fixed arrays it is combined with must come from one stream, one
    weighting and one set of means, or J is a different polynomial (statistics are combined, never re-derived)."""
    bad = {}
    for k, v in (ref or {}).items():
        if v is None or k not in fp:
            continue
        a = fp[k]
        if k in STREAM_COUNTS:
            if int(a) != int(v):
                bad[k] = (int(a), int(v))
        elif not abs(float(a) - float(v)) <= rtol * max(abs(float(v)), 1e-300):
            bad[k] = (float(a), float(v))
    if bad:
        raise ValueError(f'{what}: the pass does not describe the stream the fixed arrays were built on '
                         f'(pass, fixed): {bad}')


def dense_tokens(tb, D, limit=1 << 26):
    """(T, D) float64 dense token matrix: references and checks only (no dense token x 32,768 inputs in production)."""
    if tb.T * D > limit:
        raise ValueError('dense tokens are for small checks only')
    X = torch.zeros(tb.T, D, dtype=F64, device=tb.device)
    X.index_put_((tb.nz_tok(), tb.idx), tb.val.to(F64), accumulate=True)
    return X


# ------------------------------------------------------------------------------------------------------------ masks
def _shifts(device):
    return torch.arange(CELLS, device=device, dtype=torch.int64)


def bits_to_mask(bits, device=None):
    """(V,) usable bits (uint64 numpy or int64 tensor) -> (V, 64) float64 mask; bit c of the little-endian word = cell c."""
    if not isinstance(bits, torch.Tensor):
        bits = torch.as_tensor(np.ascontiguousarray(np.asarray(bits, dtype=np.uint64)).view(np.int64))
    b = bits.to(bits.device if device is None else device, torch.int64)
    return ((b[:, None] >> _shifts(b.device)) & 1).to(F64)


def mask_to_bits(mask):
    """(V, 64) 0/1 -> (V,) int64 bits (inverse of bits_to_mask)."""
    return (mask.to(torch.int64) << _shifts(mask.device)).sum(1)


def token_mask(tb):
    """(V, 64) float64 mask of the cells present in the batch (E_i)."""
    m = torch.zeros(tb.V, CELLS, dtype=F64, device=tb.device)
    m[tb.tok_view, tb.tok_cell] = 1.0
    return m


def unique_masks(mask):
    """Distinct footprints of a batch: (unique rows (U, 64), inverse (V,)). Deduplicated per batch, never cached per bitset
    across the corpus (R27; solver I13)."""
    keys = mask_to_bits(mask)
    uk, inv = torch.unique(keys, sorted=True, return_inverse=True)
    first = torch.full((uk.numel(),), mask.shape[0], dtype=torch.int64, device=mask.device)
    first.scatter_reduce_(0, inv, torch.arange(mask.shape[0], device=mask.device), reduce='amin')
    return mask[first], inv


def mask_mats(mu, K, Kd):
    """Per footprint: C_B = (1/n) sum_E K_cc and Gamma = Bbar^T Bbar = (1/n^2) sum_{c,c' in E} K_cc', contractions of the
    64 x 64 x Q x Q tensor K_cc' = B_c^T B_c' (solver 2.7, I13)."""
    n = mu.sum(1)
    Q = K.shape[2]
    CB = torch.einsum('uc,cpq->upq', mu, Kd) / n[:, None, None]
    Gam = torch.empty(mu.shape[0], Q, Q, dtype=F64, device=mu.device)
    Kf = K.reshape(CELLS * CELLS, Q * Q)
    for a, M2 in _mask_outer_chunks(mu):
        Gam[a:a + M2.shape[0]] = (M2 @ Kf).view(-1, Q, Q) / (n[a:a + M2.shape[0]] ** 2)[:, None, None]
    return CB, Gam


def _mask_outer_chunks(mu, rows=1024):
    """Chunks (start, (u, 64*64) outer products m_u m_u^T) for footprint contractions as single GEMMs."""
    for a in range(0, mu.shape[0], rows):
        m = mu[a:a + rows]
        yield a, (m[:, :, None] * m[:, None, :]).reshape(m.shape[0], CELLS * CELLS)


# ------------------------------------------------------------------------------------------------------------ grid
def grid_edges(device=None):
    """The 112 undirected horizontal / vertical adjacencies of the 8 x 8 grid (cell = 8 row + column; no wrap; spec §4.2)."""
    e = [(8 * r + c, 8 * r + c + 1) for r in range(8) for c in range(7)] + \
        [(8 * r + c, 8 * (r + 1) + c) for r in range(7) for c in range(8)]
    return torch.tensor(e, dtype=torch.int64, device=device)


def supported_edges(pi):
    """Grid edges with both endpoints at supported positions (pi_c > 0); edges at unsupported positions are omitted."""
    e = grid_edges(pi.device)
    sup = pi > 0
    return e[sup[e[:, 0]] & sup[e[:, 1]]]


def field_penalty(B, pi):
    """R(B) = (1/|edges|) sum_(c,d) ||B_c - B_d||_F^2 over supported grid edges (spec §4.2); 0 without edges or at Q = 0."""
    e = supported_edges(pi)
    if B.shape[2] == 0 or len(e) == 0:
        return torch.zeros((), dtype=F64, device=B.device)
    return ((B[e[:, 0]] - B[e[:, 1]]) ** 2).sum() / len(e)


def field_laplacian(pi):
    """(64, 64) Laplacian L of the supported grid with sum_(c,d) ||B_c - B_d||^2 = sum_cc' L_cc' tr(B_c^T B_c'), and the
    edge count."""
    e = supported_edges(pi)
    L = torch.zeros(CELLS, CELLS, dtype=F64, device=pi.device)
    if len(e):
        one = torch.ones(len(e), dtype=F64, device=pi.device)
        for i, j, v in ((0, 1, -one), (1, 0, -one), (0, 0, one), (1, 1, one)):
            L.index_put_((e[:, i], e[:, j]), v, accumulate=True)
    return L, int(len(e))


# ============================================================================================================ state
@dataclass
class Penalties:
    """Regularisation (spec §4.2; amendment §1.1; regularisation choices, not variance components): alpha (token
    preservation vs scene structure), lambda_a, lambda_q (view ridge), lambda_B (field smoothness), lambda_f (head ridge,
    inside F_geo), beta (weight of F_geo in F = F_visual + beta F_geo; 0 = no geography, the criterion this module fits)."""
    alpha: float
    lambda_a: float
    lambda_q: float
    lambda_B: float
    lambda_f: float
    beta: float = 0.0

    def lam(self, H, Q, device=None):
        """diag(Lambda) = (lambda_a 1_H, lambda_q 1_Q)."""
        return torch.cat([torch.full((H,), float(self.lambda_a), dtype=F64, device=device),
                          torch.full((Q,), float(self.lambda_q), dtype=F64, device=device)])


@dataclass
class State:
    """Model state (spec §4.1): W (D, H) orthonormal; B (64, H, Q) with sum_c pi_c B_c = 0 and sum_c pi_c B_c^T B_c = I_Q
    (B_c = 0 where pi_c = 0); training means mu_c (64, D) (cells with pi_c = 0 carry mu) and mu (D,); support pi (64,);
    penalties; heads: a geographic head model or None (f = 0). The engine reads a head model only through this protocol
    (geo.HeadBank, geo_heads.Heads): f(coords) -> (V, H+Q) with zero rows for non-finite coordinates; penalty() ->
    sum_b ||U_b||_F^2; width; insert_columns(at, k); rotate_a(R, H); copy(); state_dict() with a 'kind' its loader is
    registered under (HEAD_LOADERS); optionally require_centred()."""
    W: torch.Tensor
    B: torch.Tensor
    mu_c: torch.Tensor
    mu: torch.Tensor
    pi: torch.Tensor
    pen: Penalties
    heads: object | None = None

    @property
    def D(self):
        return int(self.W.shape[0])

    @property
    def H(self):
        return int(self.W.shape[1])

    @property
    def Q(self):
        return int(self.B.shape[2])

    @property
    def device(self):
        return self.W.device

    def clone(self):
        return State(self.W.clone(), self.B.clone(), self.mu_c.clone(), self.mu.clone(), self.pi.clone(),
                     replace(self.pen), None if self.heads is None else self.heads.copy())

    def U(self):
        return None if self.heads is None else getattr(self.heads, 'U', None)


def cell_means(cell_sums, pi, mu):
    """mu_c = sum_i w_ic x_ic / pi_c, and mu where pi_c = 0 (spec §4.1: no learned positional effect there)."""
    out = mu[None, :].expand(CELLS, -1).clone()
    sup = pi > 0
    out[sup] = cell_sums[sup] / pi[sup, None]
    return out


def token_moments(batches, D, device=None):
    """Small-problem moments of a stream (spec §4.1): pi_c = sum_i w_ic, mu_c (mu where pi_c = 0), mu = sum_c pi_c mu_c.
    Production moments come from moments.py; this is the reference."""
    pi = torch.zeros(CELLS, dtype=F64, device=device)
    sums = torch.zeros(CELLS, D, dtype=F64, device=device)
    for b in _batch_iter(batches):
        tb = as_torch(b, device)
        w = (tb.omega / tb.n_cells)[tb.tok_view]
        pi.index_add_(0, tb.tok_cell, w)
        _tok_scatter(tb, w[:, None], sums.view(CELLS, D, 1))
    mu = sums.sum(0) / pi.sum()
    return pi, cell_means(sums, pi, mu), mu


def centring_basis(pi):
    """Orthonormal basis O (n+, n+ - 1) of the complement of sqrt(pi) over the supported cells, by one Householder
    reflection (deterministic, no sign ambiguity), and the supported cell index. B is centred iff sqrt(pi) B lies in the
    range of O (spec §4.1 'Sigma_c pi_c B_c = 0')."""
    idx = (pi > 0).nonzero().flatten()
    v = pi[idx].sqrt()
    v = v / v.norm()
    n = len(idx)
    e = torch.zeros(n, dtype=F64, device=pi.device)
    e[0] = 1.0
    u = v - e
    Hh = torch.eye(n, dtype=F64, device=pi.device)
    if float(u.norm()) > 1e-15:
        Hh = Hh - 2.0 * torch.outer(u, u) / (u @ u)
    return Hh[:, 1:], idx


def constrain_fields(F, pi, B_old=None, tol=1e-10):
    """Centre and pi-whiten candidate fields F (64, H, k), in order, against existing columns B_old (64, H, Q0): Gram-Schmidt
    in <F, G>_pi = sum_c pi_c tr(F_c^T G_c) on the centred subspace. Rank-deficient columns are dropped and counted, never
    padded (spec §4.1; solver 2.5). Returns (new columns (64, H, k'), receipt)."""
    O, idx = centring_basis(pi)
    sp = pi[idx].sqrt()
    H, k = F.shape[1], F.shape[2]

    def to_g(X):
        return torch.einsum('ck,chq->khq', O, X[idx] * sp[:, None, None]).reshape(-1, X.shape[2])

    Q0 = 0 if B_old is None else B_old.shape[2]
    basis = to_g(B_old) if Q0 else torch.zeros(O.shape[1] * H, 0, dtype=F64, device=F.device)
    raw = (F[idx] * sp[:, None, None]).pow(2).sum((0, 1)).sqrt()
    Gc = to_g(F)
    kept, dropped = [], []
    for j in range(k):
        g = Gc[:, j].clone()
        for _ in range(2):
            g = g - basis @ (basis.T @ g)
        nrm = float(g.norm())
        if nrm <= tol * max(float(raw[j]), 1e-300):
            dropped.append(j)
            continue
        basis = torch.cat([basis, (g / nrm)[:, None]], 1)
        kept.append(j)
    new = basis[:, Q0:]
    out = torch.zeros(CELLS, H, new.shape[1], dtype=F64, device=F.device)
    if new.shape[1]:
        out[idx] = torch.einsum('ck,khq->chq', O, new.reshape(O.shape[1], H, -1)) / sp[:, None, None]
    return out, dict(kept=kept, dropped=dropped)


def constraint_residuals(state):
    """max |W^T W - I|, max |sum_c pi_c B_c|, max |sum_c pi_c B_c^T B_c - I_Q| (spec §4.1; NUMERICS tolerances)."""
    W, B, pi = state.W, state.B, state.pi
    r = dict(orthonormality=float((W.T @ W - torch.eye(W.shape[1], dtype=F64, device=W.device)).abs().max()) if W.shape[1] else 0.0)
    if B.shape[2]:
        r['centring'] = float(torch.einsum('c,chq->hq', pi, B).abs().max())
        r['whitening'] = float((torch.einsum('c,chp,chq->pq', pi, B, B) - torch.eye(B.shape[2], dtype=F64, device=B.device)).abs().max())
    else:
        r['centring'] = r['whitening'] = 0.0
    return r


def polar(X):
    """Orthonormal polar factor of a tall matrix: QR, then SVD of the small factor, float64 (solver 2.2). Returns
    (polar factor, singular values)."""
    Qm, R = torch.linalg.qr(X)
    U, s, Vh = torch.linalg.svd(R)
    return Qm @ (U @ Vh), s


def sign_fix(M):
    """Column signs by the registered rule (CONTRACT sign_rule 'largest_abs_field_loading_positive', spec §8): the entry of
    largest absolute value in each column is made positive (first index on ties). Returns (M signed, signs)."""
    if M.shape[1] == 0:
        return M, torch.ones(0, dtype=M.dtype, device=M.device)
    i = M.abs().argmax(0)
    s = torch.sign(M[i, torch.arange(M.shape[1], device=M.device)])
    s[s == 0] = 1.0
    return M * s, s


# ============================================================================================================ operators
class SymOp:
    """Symmetric D x D operator: dense, or an upper-form accumulator R (S = R + R^T - diag R; solver 2.6), minus an optional
    low-rank correction sum_k c_k l_k l_k^T (S = G_w - sum_c pi_c mu_c mu_c^T, R33), or a callable X -> S X. `identity`
    carries what an accumulated operand was built from (accumulate_Sb)."""

    def __init__(self, dense=None, upper=None, low=None, fn=None, trace=None, dim=None, identity=None):
        self.dense, self.upper, self.low, self.fn = dense, upper, low, fn
        self._trace = trace
        self.identity = identity
        self.dim = dim or (dense.shape[0] if dense is not None else upper.shape[0] if upper is not None else None)

    @property
    def device(self):
        src = self.dense if self.dense is not None else self.upper
        return src.device if src is not None else (self.low[0].device if self.low is not None else torch.device('cpu'))

    def mm(self, X):
        if self.fn is not None:
            Y = self.fn(X)
        elif self.dense is not None:
            Y = self.dense @ X
        else:
            Y = self.upper @ X + self.upper.T @ X - torch.diagonal(self.upper)[:, None] * X
        if self.low is not None:
            L, c = self.low
            Y = Y - L.T @ (c[:, None] * (L @ X))
        return Y

    def trace(self):
        if self._trace is not None:
            return torch.as_tensor(self._trace, dtype=F64)
        t = torch.diagonal(self.dense if self.dense is not None else self.upper).sum()
        if self.low is not None:
            L, c = self.low
            t = t - (c * (L ** 2).sum(1)).sum()
        return t

    def rows(self, a, b, device=None, low=True):
        """Rows a:b of the dense matrix ((b - a) x D float64 on `device`) without forming the matrix (low=False leaves out
        the low-rank correction)."""
        dev = self.device if device is None else torch.device(device)
        n = self.dim
        if self.fn is not None:
            E = torch.zeros(n, b - a, dtype=F64, device=dev)
            E[a:b] = torch.eye(b - a, dtype=F64, device=dev)
            R = self.fn(E).to(dev, F64).T.contiguous()                    # symmetric: columns a:b are rows a:b
        elif self.dense is not None:
            R = self.dense[a:b].to(dev, F64)
        else:
            R = self.upper[a:b].to(dev, F64) + self.upper[:, a:b].T.to(dev, F64)
            R[:, a:b].diagonal().sub_(torch.diagonal(self.upper)[a:b].to(dev, F64))
        if low and self.low is not None:
            L, c = self.low
            R = R - (L[:, a:b].T.to(dev, F64) * c.to(dev, F64)[None, :]) @ L.to(dev, F64)
        return R

    def add_to(self, X, alpha=1.0, block=ROW_BLOCK):
        """X += alpha * operator, in place, row block by row block (X dense (D, D) on any device; no D x D temporary)."""
        for a in range(0, self.dim, block):
            b = min(self.dim, a + block)
            X[a:b].add_(self.rows(a, b, X.device, low=False), alpha=float(alpha))
        if self.low is not None:
            L, c = self.low
            L = L.to(X.device, F64)
            X.addmm_(L.T, c.to(X.device, F64)[:, None] * L, alpha=-float(alpha))
        return X

    def to_dense(self, device=None, copy=False, block=ROW_BLOCK):
        """Dense float64 matrix on `device` (default the operator's), assembled in one D x D buffer (solver 2.6): the dense
        part copied by row blocks, the upper form's transpose added by row blocks, the low-rank correction by one in-place
        GEMM; a callable operator column block by column block (O(D^3): small problems only). No identity GEMM and no
        further D x D temporary. Without `copy`, a plain dense operator on that device is returned itself (read only)."""
        dev = self.device if device is None else torch.device(device)
        if self.dense is not None and self.low is None and not copy and self.dense.device == dev:
            return self.dense
        X = torch.zeros(self.dim, self.dim, dtype=F64, device=dev)
        return self.add_to(X, 1.0, block)


def as_op(S):
    if isinstance(S, SymOp):
        return S
    return SymOp(dense=S, identity=getattr(S, 'mlaxes_identity', None))


def _sb_identity(Sb):
    """What an S_b operand was accumulated from (accumulate_Sb's record), or None for a bare matrix."""
    return Sb.identity if isinstance(Sb, SymOp) else getattr(Sb, 'mlaxes_identity', None)


@dataclass
class Fixed:
    """Data-only arrays of Set B (solver 2.1): S (cell-centred second moment, R33), tr S, and S_b(lambda_a) = sum_i
    (omega_i/d_i) p~_i p~_i^T when alpha > 0 needs it. S depends on the stream, its weights and its means; S_b also on
    lambda_a and on the shrink rule through d_i. Recorded with them and checked against every pass (check_stream):
    `stream` = fingerprint of the data S was built from, `shrink` = identity of the rule S_b was accumulated with,
    `Sb_stream` = fingerprint of the batches S_b was accumulated over, `Sb_gemm` = its batch-GEMM dtype."""
    S: SymOp
    trS: torch.Tensor
    Sb: SymOp | None = None
    lambda_a: float | None = None
    meta: dict = field(default_factory=dict)
    shrink: str | None = None
    stream: dict | None = None
    Sb_stream: dict | None = None
    Sb_gemm: str | None = None


def _moments_stream(moments, pi):
    """Fingerprint of a moments stream (moments.load_moments keys; absent keys are not checked)."""
    fp = {k: moments[m] for k, m in (('views', 'n_views'), ('tokens', 'n_tokens'), ('nnz', 'nnz'), ('sq', 'trace'))
          if moments.get(m) is not None}
    fp['mass'] = float(pi.sum())
    return fp


def data_stats(moments, device=None, Sb=None, lambda_a=None, shrink=None):
    """Fixed arrays from moments products (INTERFACES): S = G_w - sum_c pi_c mu_c mu_c^T (cell-centred, alpha = 0 PCA, solver
    a2) and S_tot = G_w - mu mu^T (global-centred, in meta; R33), G_w kept once as a dense float64 operand; S_b supplied
    when alpha > 0 (`accumulate_Sb`, whose record of lambda_a, shrink rule and stream is taken over and checked against the
    moments' stream; a bare S_b matrix needs lambda_a= and shrink=, the rule it was accumulated with). The moments' stream
    fingerprint (views, tokens, nonzeros, mass, A[||x||^2]) and tr S are checked by every pass against its own sums."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Gw = moments['G'] if isinstance(moments['G'], torch.Tensor) else torch.as_tensor(np.asarray(moments['G']))
    Gw = Gw.to(device, F64)
    pi = torch.as_tensor(np.asarray(moments['pi']) if not isinstance(moments['pi'], torch.Tensor) else moments['pi']).to(device, F64)
    mu_c = torch.as_tensor(np.asarray(moments['mu_c']) if not isinstance(moments['mu_c'], torch.Tensor) else moments['mu_c']).to(device, F64)
    mu = torch.as_tensor(np.asarray(moments['mu']) if not isinstance(moments['mu'], torch.Tensor) else moments['mu']).to(device, F64)
    S = SymOp(dense=Gw, low=(mu_c, pi))
    S_tot = SymOp(dense=Gw, low=(mu[None, :], torch.ones(1, dtype=F64, device=Gw.device)))
    stream = _moments_stream(moments, pi)
    sid = sb_stream = sb_gemm = None
    if Sb is not None:
        ident = _sb_identity(Sb)
        if ident is not None:
            if lambda_a is not None and float(lambda_a) != float(ident['lambda_a']):
                raise ValueError(f'S_b was accumulated with lambda_a={ident["lambda_a"]}, not {lambda_a}')
            if shrink is not None and shrink_identity(shrink) != ident['shrink']:
                raise ValueError(f'S_b was accumulated with shrink {ident["shrink"]}, not {shrink_identity(shrink)}')
            lambda_a, sid, sb_stream, sb_gemm = float(ident['lambda_a']), ident['shrink'], ident['stream'], ident['gemm']
            check_stream(sb_stream, {k: v for k, v in stream.items()}, 'S_b against the moments')
        elif lambda_a is None or shrink is None:
            raise ValueError('a bare S_b matrix needs lambda_a= and shrink= (the rule it was accumulated with)')
        else:
            sid = shrink_identity(shrink)
    return Fixed(S=S, trS=S.trace(), Sb=None if Sb is None else as_op(Sb), lambda_a=lambda_a, meta=dict(S_tot=S_tot),
                 shrink=sid, stream=stream, Sb_stream=sb_stream, Sb_gemm=sb_gemm)


def accumulate_Sb(batches, mu_c, shrink='kappa', lambda_a=0.01, gemm=None, block=ROW_BLOCK):
    """S_b(lambda_a) = sum_i (omega_i / d_i) p~_i p~_i^T, d_i = 1 + s_i lambda_a (solver 2.1, 2.6), from pooled vectors
    densified in the gemm dtype (p~_i = p_i - mean_E mu_c formed in place: no V x D float64 block), batch GEMMs in row
    blocks summed in float64. The result records lambda_a, the shrink identity, the gemm dtype and the fingerprint of its
    batches (`mlaxes_identity`), which data_stats takes over and every pass checks."""
    gemm = gemm or GEMM
    dev = mu_c.device
    D = mu_c.shape[1]
    Sb = torch.zeros(D, D, dtype=F64, device=dev)
    fp = stream_fingerprint()
    mu_g = mu_c.to(gemm)
    for b in _batch_iter(batches):
        tb = as_torch(b, dev)
        s = shrink_of(shrink, tb)
        fingerprint_add(fp, tb)
        Pt = pooled(tb, D, gemm)
        Pt.addmm_((token_mask(tb) / tb.n_cells[:, None]).to(gemm), mu_g, alpha=-1.0)
        cPt = Pt * (tb.omega / (1.0 + s * lambda_a)).to(gemm)[:, None]
        for a in range(0, D, block):
            Sb[a:a + block] += (Pt[:, a:a + block].T @ cPt).to(F64)
        del Pt, cPt
    Sb.mlaxes_identity = dict(kind='S_b', lambda_a=float(lambda_a), shrink=shrink_identity(shrink), stream=fp,
                              gemm=str(gemm).replace('torch.', ''))
    return Sb


def fixed_dense(batches, mu_c, shrink='kappa', lambda_a=None, gemm=None):
    """Dense S = A[x~ x~^T], tr S and (when lambda_a is given) S_b for small problems (references and checks), with the
    stream fingerprint and the S_b record a pass checks (Fixed)."""
    src = _reiterable(batches, 'fixed_dense (S, then S_b)')
    dev = mu_c.device
    D = mu_c.shape[1]
    S = torch.zeros(D, D, dtype=F64, device=dev)
    fp = stream_fingerprint()
    for b in src():
        tb = as_torch(b, dev)
        fingerprint_add(fp, tb)
        X = dense_tokens(tb, D) - mu_c[tb.tok_cell]
        w = (tb.omega / tb.n_cells)[tb.tok_view]
        S += X.T @ (w[:, None] * X)
    Sb = None if lambda_a is None else accumulate_Sb(src(), mu_c, shrink, lambda_a, gemm=gemm or F64)
    ident = None if Sb is None else Sb.mlaxes_identity
    return Fixed(S=SymOp(dense=S), trS=torch.diagonal(S).sum(), Sb=None if Sb is None else SymOp(dense=Sb, identity=ident),
                 lambda_a=lambda_a, shrink=None if ident is None else ident['shrink'], stream=fp,
                 Sb_stream=None if ident is None else ident['stream'], Sb_gemm=None if ident is None else ident['gemm'])


# ============================================================================================================ view solve
def _tables(state, gemm):
    """Per-state tables of a pass: nu_c = W^T mu_c, Bcat (H, 64Q), W B_c (64, D, Q), B_c^T nu_c, K_cc' = B_c^T B_c'."""
    W, B = state.W, state.B
    D, H = W.shape
    Q = B.shape[2]
    t = dict(D=D, H=H, Q=Q, nu=state.mu_c @ W, Wg=W.to(gemm))
    if Q:
        Bcat = B.permute(1, 0, 2).reshape(H, CELLS * Q)
        WBf = W @ Bcat
        K = torch.einsum('chp,dhq->cdpq', B, B)
        t.update(Bcat=Bcat, WBf=WBf, WBg=WBf.to(gemm), WB=WBf.view(D, CELLS, Q).permute(1, 0, 2).contiguous().to(gemm),
                 muWB=state.mu_c @ WBf, bnu=torch.einsum('chq,ch->cq', B, t['nu']), K=K,
                 Kd=torch.diagonal(K, dim1=0, dim2=1).permute(2, 0, 1).contiguous())
    return t


def _cellmean(mn, X):
    """(V, Q): mean over E_i of per-cell rows X (V, 64, Q)."""
    return torch.einsum('vc,vcq->vq', mn, X)


def _solve_views(tb, state, s, f, tabs, gemm, need_a=False, route='auto', P=None, faB=None):
    """Exact view solve (spec §4.2; amendment §1.2; solver a3, a4, 2.3). Training and visual inference call it with f = None:
        q_i = S_i^-1 [ h^q_i - Bbar_i^T ybar_i / d_i ],  S_i = C_B,i + s_i lambda_q I - Bbar_i^T Bbar_i / d_i,
        a_i = (ybar_i - Bbar_i q_i) / d_i.
    With f (the optional fusion product of amendment §1.3 item 3 only) the right-hand side is h_i + s_i Lambda f_i:
        q_i = S_i^-1 [ h^q_i + s_i lambda_q f_q - Bbar_i^T (ybar_i + s_i lambda_a f_a) / d_i ],
        a_i = (ybar_i + s_i lambda_a f_a - Bbar_i q_i) / d_i.
    ybar_i = W^T p~_i comes from the densified pooled vector, h^q_i from per-token dots with W B_c, and the footprint
    matrices from K_cc' per distinct mask of the batch. Bbar^T ybar is taken through H or 64Q columns, whichever is fewer."""
    D, H, Q = tabs['D'], tabs['H'], tabs['Q']
    pen = state.pen
    V = tb.V
    mask = token_mask(tb)
    n = tb.n_cells
    mn = mask / n[:, None]
    d = 1.0 + s * pen.lambda_a
    if P is None:
        P = pooled(tb, D, gemm)
    r = dict(mask=mask, n=n, mn=mn, d=d, P=P, chol_fail=0)
    fa = None if f is None else f[:, :H]
    fq = None if f is None else f[:, H:]
    pooled_route = Q > 0 and (route == 'pooled' or (route == 'auto' and H > CELLS * Q))
    ybar = (P @ tabs['Wg']).to(F64) - mn @ tabs['nu'] if (need_a or Q == 0 or not pooled_route) else None
    r['ybar'] = ybar
    if Q == 0:
        va = ybar if fa is None else ybar + (s * pen.lambda_a)[:, None] * fa
        r.update(q=ybar.new_zeros(V, 0), a=va / d[:, None])
        return r
    hq = (_vsum(tb, _tok_dots(tb, tabs['WB'], gemm).to(F64)) - mask @ tabs['bnu']) / n[:, None]
    if pooled_route:
        Pg = ((P @ tabs['WBg']).to(F64) - mn @ tabs['muWB']).view(V, CELLS, Q)      # p~_i . W B_c, 64Q columns
    else:
        Pg = (ybar @ tabs['Bcat']).view(V, CELLS, Q)                                # ybar_i^T B_c, H columns
    rhs = hq - _cellmean(mn, Pg) / d[:, None]
    if f is not None:
        fB = faB if faB is not None else fa @ tabs['Bcat']
        rhs = rhs + (s * pen.lambda_q)[:, None] * fq - (s * pen.lambda_a / d)[:, None] * _cellmean(mn, fB.view(V, CELLS, Q))
    mu_u, inv = unique_masks(mask)
    CB, Gam = mask_mats(mu_u, tabs['K'], tabs['Kd'])
    I = torch.eye(Q, dtype=F64, device=tb.device)
    Sm = CB[inv] + (s * pen.lambda_q)[:, None, None] * I - Gam[inv] / d[:, None, None]
    L, info = torch.linalg.cholesky_ex(Sm)
    q = torch.cholesky_solve(rhs[..., None], L)[..., 0]
    bad = info != 0
    if bool(bad.any()):
        q[bad] = (torch.linalg.pinv(Sm[bad], hermitian=True) @ rhs[bad][..., None])[..., 0]
        r['chol_fail'] = int(bad.sum())
    r.update(q=q, hq=hq, Sm=Sm, inv=inv, CB=CB, Gam=Gam, mu_u=mu_u)
    if need_a:
        va = ybar if fa is None else ybar + (s * pen.lambda_a)[:, None] * fa
        Bq = (mn[:, :, None] * q[:, None, :]).reshape(V, CELLS * Q) @ tabs['Bcat'].T
        r.update(a=(va - Bq) / d[:, None], Bq=Bq)
    return r


def view_solve(tb, state, shrink='kappa', f=None, gemm=None, route='auto'):
    """theta_i = (M_i + s_i Lambda)^-1 h_i, M_i = mean_E A_c^T A_c, h_i = mean_E A_c^T y_ic, by the exact Schur block form
    (spec §4.2; amendment §1.2; solver a3, a4, 2.3): the scene update and the primary query score, identical, with no query
    GPS (coordinates are never read here). `shrink` s_i multiplies Lambda (kappa_i = 64/|E_i|). f = None is that visual
    solve. A given f (V, H+Q) returns instead the geographically conditioned view coefficient (M_i + s_i Lambda)^-1 (h_i +
    s_i Lambda f_i) of amendment §1.3 item 3: "a regularized fusion product, not the primary visual score or a datum for
    training the head"; no training computation of the engine passes f. Footprint matrices are deduplicated per batch and
    computed on the fly (R27). Returns theta (V, H+Q) float64."""
    gemm = gemm or GEMM
    tb = as_torch(tb, state.device)
    s = shrink_of(shrink, tb)
    tabs = _tables(state, gemm)
    f = None if f is None else torch.as_tensor(f).to(tb.device, F64)
    r = _solve_views(tb, state, s, f, tabs, gemm, need_a=True, route=route)
    return torch.cat([r['a'], r['q']], 1)


def _A_cells(B, H):
    """(64, H, H+Q): A_c = [I_H, B_c] (spec §4.1)."""
    I = torch.eye(H, dtype=F64, device=B.device).expand(CELLS, H, H)
    return torch.cat([I, B], 2)


def view_solve_dense(tb, state, shrink='kappa', f=None):
    """Dense reference of view_solve (checks only): per-view (M_i + s_i Lambda) theta = h_i + s_i Lambda f_i from dense
    tokens, M_i = mean_E A_c^T A_c, h_i = mean_E A_c^T y_ic."""
    tb = as_torch(tb, state.device)
    s = shrink_of(shrink, tb)
    H, Q = state.H, state.Q
    K = H + Q
    y = (dense_tokens(tb, state.D) - state.mu_c[tb.tok_cell]) @ state.W
    A = _A_cells(state.B, H)
    AtA = torch.einsum('chj,chk->cjk', A, A)
    n = tb.n_cells
    M = (token_mask(tb) @ AtA.reshape(CELLS, -1)).view(tb.V, K, K) / n[:, None, None]
    h = _vsum(tb, torch.einsum('thk,th->tk', A[tb.tok_cell], y)) / n[:, None]
    lam = state.pen.lam(H, Q, tb.device)
    rhs = h if f is None else h + s[:, None] * lam * torch.as_tensor(f).to(tb.device, F64)
    return torch.linalg.solve(M + s[:, None, None] * torch.diag(lam), rhs[..., None])[..., 0]


def _heads_coords(tb, heads):
    """With a head model present, a batch must carry its coordinates: R55 (a zero geographic term, the visual loss kept)
    applies to a capture whose coordinate is non-finite, never to a batch delivered without coordinates (ValueError); a
    model that needs centring must be centred (spec §4.3; amendment §2.2)."""
    if heads is None:
        return None
    if tb.coords is None:
        raise ValueError('geographic heads are present but the batch carries no coordinates: R55 applies to non-finite '
                         'coordinates only; deliver capture_e/capture_n with the views')
    check = getattr(heads, 'require_centred', None)
    if check is not None:
        check()
    return tb.coords


def f_of(tb, state, f='heads'):
    """Geographic prediction per view (product 2 of amendment §1.3, the field coefficient f(s)): 'heads' ->
    state.heads.f(coords) (zero rows for non-finite coordinates, R55; None without heads; a batch without coordinates is
    refused when heads are present); None -> none; a callable(tb) or a (V, H+Q) array. Never an input of the view solve."""
    if f is None:
        return None
    if isinstance(f, str) and f == 'heads':
        if state.heads is None:
            return None
        return state.heads.f(_heads_coords(tb, state.heads))
    out = f(tb) if callable(f) else f
    return None if out is None else torch.as_tensor(out).to(tb.device, F64)


def known_coords(tb):
    """delta_i (amendment §1.1): True where the view's recorded coordinate is usable (finite); a batch without coordinates
    has none."""
    if tb.coords is None:
        return torch.zeros(tb.V, dtype=torch.bool, device=tb.device)
    return torch.isfinite(tb.coords).all(1)


def _plain_key(key):
    """A batch key that a weights-only checkpoint load accepts: int, str, or a tuple of them (numpy scalars converted)."""
    if isinstance(key, np.generic):
        key = key.item()
    if isinstance(key, tuple):
        return tuple(_plain_key(k) for k in key)
    if isinstance(key, (bool, int, str)):
        return key
    raise TypeError(f'batch key {key!r} ({type(key).__name__}) cannot be checkpointed; use int or str')


# ============================================================================================================ statistics
@dataclass
class Stats:
    """Set B of the visual criterion T + alpha F_visual (solver 2.1; amendment §1.2 "Preserve their visual-only special
    cases and existing sparse identities"): fixed data arrays (S, tr S, S_b) and per-pass arrays at the pass's q
    (dT_c = sum_i w_ic (x~_ic - p~_i/d_i) q_i^T, Q_c = sum_i w_ic q_i q_i^T, Qt_cc' = sum_i omega_i m_ic m_ic' q_i q_i^T
    /(d_i n_i^2), s_q = sum_i omega_i s_i ||q_i||^2). T + alpha F_visual is a polynomial in (W, B) with these
    coefficients; `terms` holds the directly accumulated pass-point terms when requested. There is no head term: the
    statistics of F_geo belong to joint.py."""
    S: SymOp
    trS: torch.Tensor
    Sb: SymOp | None
    dT: torch.Tensor
    Qc: torch.Tensor
    Qt: torch.Tensor
    sq: torch.Tensor
    lambda_a: float
    lambda_q: float
    W_pass: torch.Tensor
    trWSbW_pass: torch.Tensor | None
    terms: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    B_pass: torch.Tensor | None = None
    _wc: dict = field(default_factory=dict, repr=False)


class PassAccumulator:
    """One data pass at a fixed (W, B) (solver 2.0 step 1): solves the visual q_i exactly per view (theta_i = (M_i + s_i
    Lambda)^-1 h_i; no coordinate and no head prediction is read, amendment §1.2) and accumulates Set B. Batches are added
    in a fixed order and the partial sums with the list of completed batch keys are checkpointable, so a resumed pass
    reproduces the same sums (CPU; CUDA index_add atomics agree to roundoff only).

    `geo` was the per-view weight of the superseded kappa-profiled head term and must be None (ValueError otherwise): the
    geographic data weight is exactly omega_i delta_i (amendment §1.1), and the statistics of F_geo are accumulated by
    joint.py through add(..., hook=), which hands each batch's solve to the caller: hook(tb, s, rec) with rec = the solve
    record (mask, n, mn, d, P = pooled vectors in the gemm dtype, ybar, q, a; at Q > 0 also hq, Bq, CB, Gam, inv, mu_u) plus
    xx = ||x||^2 and xt2 = ||x - mu_c||^2 per token.

    With `fixed` arrays, finalize refuses (ValueError) a pass that does not describe their stream (counts, mass, A[||x||^2]
    and tr S = sum w ||x - mu_c||^2 against the pass's own sums, check_stream), an S_b of another lambda_a, shrink rule or
    stream, and an S_b whose tr(W^T S_b W) at the pass basis differs from the pass's own sum beyond the batch-GEMM precision
    (SB_RTOL): J would otherwise be a different polynomial and steps would be accepted on it."""

    def __init__(self, state, shrink='kappa', fixed=None, geo=None, dense_data=False, terms=True, gemm=None, route='auto'):
        if geo is not None:
            raise ValueError('the kappa-profiled geographic head term is superseded (amendment §1.2): the visual pass takes '
                             'no geographic weight; F_geo, with data weight omega_i delta_i, is accumulated by joint.py')
        self.state, self.shrink, self.fixed = state, shrink, fixed
        self.dense_data, self.terms, self.route = dense_data, terms, route
        self.gemm = gemm or GEMM
        dev, D, H, Q = state.device, state.D, state.H, state.Q
        self.tabs = _tables(state, self.gemm)
        z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
        self.acc = dict(dT=z(CELLS, D, Q), Qc=z(CELLS, Q, Q), Qt=z(CELLS, CELLS, Q, Q), sq=z(()), trS=z(()), mass=z(()),
                        xsq=z(()))
        if dense_data:
            self.acc.update(S=z(D, D), Sb=z(D, D))
        if terms:
            self.acc.update(th=z(()), thMth=z(()), ridge_a=z(()), ridge_q=z(()), trWSbW=z(()))
        self.count = dict(views=0, tokens=0, nnz=0, batches=0, chol_fail=0)
        self.keys = []

    def add(self, batch, key=None, hook=None):
        st, pen, tabs, gemm, a = self.state, self.state.pen, self.tabs, self.gemm, self.acc
        D, H, Q = st.D, st.H, st.Q
        key = _plain_key(key if key is not None else self.count['batches'])
        tb = as_torch(batch, st.device)
        s = shrink_of(self.shrink, tb)
        V = tb.V
        om = tb.omega
        d = 1.0 + s * pen.lambda_a
        r = _solve_views(tb, st, s, None, tabs, gemm, need_a=self.terms or hook is not None, route=self.route)
        q, mask, n, mn, P = r['q'], r['mask'], r['n'], r['mn'], r['P']
        wv = om / n
        mw = mask * wv[:, None]
        # stream sums: mass, A[||x||^2] and tr S = sum_t w_t ||x_t - mu_c||^2 (checked against the fixed arrays)
        xx = _tok_sq(tb)
        xt2 = xx - 2.0 * _tok_rowdot(tb, st.mu_c) + (st.mu_c ** 2).sum(1)[tb.tok_cell]
        a['trS'] += (wv[tb.tok_view] * xt2).sum()
        a['xsq'] += (wv[tb.tok_view] * xx).sum()
        a['mass'] += om.sum()
        mu_c = st.mu_c
        if Q:
            qq = q[:, :, None] * q[:, None, :]
            a['Qc'] += torch.einsum('vc,vpq->cpq', mw, qq)
            Zu = torch.zeros(r['mu_u'].shape[0], Q, Q, dtype=F64, device=tb.device).index_add_(
                0, r['inv'], (om / (d * n * n))[:, None, None] * qq)
            for u0, M2 in _mask_outer_chunks(r['mu_u']):                     # Qt_cc' = sum_u m_uc m_uc' Zu_u
                a['Qt'] += (M2.T @ Zu[u0:u0 + M2.shape[0]].reshape(-1, Q * Q)).view(CELLS, CELLS, Q, Q)
            a['sq'] += (om * s * (q * q).sum(1)).sum()
            _tok_scatter(tb, (wv[:, None] * q)[tb.tok_view], a['dT'])
            a['dT'] -= mu_c[:, :, None] * (mw.T @ q)[:, None, :]
            Z = ((mw / d[:, None])[:, :, None] * q[:, None, :]).reshape(V, CELLS * Q)
            PtZ = (P.T @ Z.to(gemm)).to(F64) - mu_c.T @ (mn.T @ Z)
            a['dT'] -= PtZ.view(D, CELLS, Q).permute(1, 0, 2)
        if self.dense_data:
            X = dense_tokens(tb, D) - mu_c[tb.tok_cell]
            a['S'] += X.T @ (wv[tb.tok_view][:, None] * X)
            Pt = pooled(tb, D, F64) - mn @ mu_c
            a['Sb'] += Pt.T @ ((om / d)[:, None] * Pt)
        if self.terms:
            ybar, A_ = r['ybar'], r['a']
            th = (A_ * ybar).sum(1)
            AA = (A_ * A_).sum(1)
            if Q:
                th = th + (q * r['hq']).sum(1)
                AA = AA + 2.0 * (A_ * r['Bq']).sum(1) + torch.einsum('vp,vpq,vq->v', q, r['CB'][r['inv']], q)
            a['th'] += (om * th).sum()
            a['thMth'] += (om * AA).sum()
            a['ridge_a'] += (om * s * pen.lambda_a * (A_ ** 2).sum(1)).sum()
            if Q:
                a['ridge_q'] += (om * s * pen.lambda_q * (q ** 2).sum(1)).sum()
            a['trWSbW'] += ((om / d) * (ybar ** 2).sum(1)).sum()
        if hook is not None:
            hook(tb, s, dict(r, xx=xx, xt2=xt2))
        self.count['views'] += V
        self.count['tokens'] += tb.T
        self.count['nnz'] += int(tb.idx.shape[0])
        self.count['batches'] += 1
        self.count['chol_fail'] += r['chol_fail']
        self.keys.append(key)
        return self

    def state_dict(self):
        return dict(acc={k: v.cpu() for k, v in self.acc.items()}, count=dict(self.count), keys=list(self.keys))

    def load_state_dict(self, sd):
        if set(sd['acc']) != set(self.acc) or any(sd['acc'][k].shape != self.acc[k].shape for k in self.acc):
            raise ValueError('checkpointed accumulators do not match this pass (state width or terms differ)')
        for k, v in sd['acc'].items():
            self.acc[k].copy_(v.to(self.acc[k].device))
        self.count = dict(sd['count'])
        self.keys = list(sd['keys'])
        return self

    def fingerprint(self):
        """The pass's stream fingerprint (stream_fingerprint keys, with tr S at the state's means)."""
        c, a = self.count, self.acc
        return dict(views=int(c['views']), tokens=int(c['tokens']), nnz=int(c['nnz']), mass=float(a['mass']),
                    sq=float(a['xsq']), trS=float(a['trS']))

    def finalize(self):
        st, a = self.state, self.acc
        fp = self.fingerprint()
        checks = {}
        fx = self.fixed
        if fx is not None:
            S, trS, Sb = fx.S, fx.trS.to(st.device, F64), fx.Sb
            check_stream(fp, dict(fx.stream or {}, trS=float(trS)), 'fixed S')
            if Sb is not None:
                if fx.lambda_a is None or float(fx.lambda_a) != float(st.pen.lambda_a):
                    raise ValueError(f'S_b was built for lambda_a={fx.lambda_a}, the state has {st.pen.lambda_a}')
                sid = shrink_identity(self.shrink)
                if fx.shrink is not None and fx.shrink != sid:
                    raise ValueError(f'S_b was accumulated with shrink {fx.shrink}, the pass uses {sid}')
                if fx.Sb_stream:
                    check_stream(fp, fx.Sb_stream, 'fixed S_b')
        elif self.dense_data:
            S, trS, Sb = SymOp(dense=a['S']), torch.diagonal(a['S']).sum(), SymOp(dense=a['Sb'])
        else:
            raise ValueError('S is needed: pass `fixed` (moments) or dense_data=True for small problems')
        if self.dense_data and Sb is None:
            Sb = SymOp(dense=a['Sb'])
        terms = {}
        if self.terms:
            terms = dict(th=a['th'], thMth=a['thMth'], ridge_a=a['ridge_a'], ridge_q=a['ridge_q'], trS_tokens=a['trS'])
        stats = Stats(S=S, trS=trS, Sb=Sb, dT=a['dT'], Qc=a['Qc'], Qt=a['Qt'], sq=a['sq'],
                      lambda_a=float(st.pen.lambda_a), lambda_q=float(st.pen.lambda_q),
                      W_pass=st.W, trWSbW_pass=a['trWSbW'] if self.terms else None, terms=terms,
                      meta=dict(self.count, keys=list(self.keys), shrink=shrink_identity(self.shrink),
                                gemm=str(self.gemm).replace('torch.', ''), fingerprint=fp, checks=checks),
                      B_pass=st.B)
        if fx is not None and Sb is not None and self.terms:
            # S_b against the pass's own sum_i (omega_i/d_i) ||W^T p~_i||^2 at the pass basis (cached for objective())
            ref, own = float(_wterms(stats, st.W)['trWSbW']), float(a['trWSbW'])
            rel = abs(ref - own) / max(abs(own), 1e-300)
            prec = 'float64' if (self.gemm == F64 and fx.Sb_gemm == 'float64') else \
                ('float32' if torch.get_float32_matmul_precision() == 'highest' else 'tf32')
            checks.update(Sb_rel=rel, Sb_tol=SB_RTOL[prec])
            if not rel <= SB_RTOL[prec]:
                raise ValueError(f'fixed S_b disagrees with the pass at its basis: tr(W^T S_b W) {ref:.12g} vs '
                                 f'{own:.12g} (relative {rel:.2e} > {SB_RTOL[prec]:.0e}); another stream, shrink rule, '
                                 f'lambda_a or means')
        return stats


def pass_stats(batches, state, shrink='kappa', geo=None, fixed=None, dense_data=False, terms=True, gemm=None, route='auto'):
    """One data pass (solver 2.0 step 1; 2.1 Set B): the visual q_i solved exactly per view at (W, B), Set B accumulated in
    float64. `shrink`: per-view multiplier of Lambda (kappa_i = 64/|E_i|). `geo` is kept for the signature and must be
    None (the superseded head-term weight; PassAccumulator). `fixed`: S (and S_b) from moments, checked against the pass
    (PassAccumulator); dense_data=True accumulates them for small problems."""
    acc = PassAccumulator(state, shrink, fixed, geo, dense_data, terms, gemm, route)
    for b in _batch_iter(batches):
        acc.add(b)
    return acc.finalize()


# ============================================================================================================ objective
def _wterms(stats, W):
    """W-dependent pieces (S W, S_b W, traces, W^T dT_c), cached per basis tensor so B steps reuse them."""
    c = stats._wc
    ref = c.get('ref')
    if ref is None or ref() is not W or c.get('version') != W._version:
        SW = stats.S.mm(W)
        if stats.Sb is not None:
            SbW = stats.Sb.mm(W)
            trSb = (W * SbW).sum()
        else:
            SbW = None
            if stats.trWSbW_pass is not None and (W is stats.W_pass or torch.equal(W, stats.W_pass)):
                trSb = stats.trWSbW_pass
            else:
                trSb = None
        WdT = torch.einsum('dh,cdq->chq', W, stats.dT) if stats.dT.shape[2] else None
        c.clear()
        c.update(ref=weakref.ref(W), version=W._version, SW=SW, SbW=SbW, trWSW=(W * SW).sum(), trWSbW=trSb, WdT=WdT)
    return c


def objective(stats, state):
    """The visual criterion T + alpha F_visual from Set B (solver 2.1; amendment §1.1), a polynomial in (W, B) at the pass's
    q with a profiled exactly:
      T + alpha F_visual = tr S - tr(W^T T_alpha W) + alpha{ -2 tr(W^T N_q) + sum_c tr(B_c Q_c B_c^T)
          - sum_cc' tr(B_c^T B_c' Qt_cc') + lambda_q s_q + lambda_B R(B) },  T_alpha = (1-alpha) S + alpha S_b,
      N_q = sum_c dT_c B_c^T.
    Returns total = T + alpha F with T = tr S - tr(W^T S W) (projection term), F (= F_visual), its parts, and
    F_rest = F + tr(W^T S_b W) (F without its W-only S_b term; B steps compare it at a common W). Without S_b and away from
    the pass basis, F is NaN (alpha = 0 needs no S_b: J = T and F_rest decides B). 'scene' (A[||y - A_c theta||^2]) and
    'ridge' (the view-ridge term) separate only at the pass state, where they are the directly accumulated pass terms
    (pass_terms); elsewhere, with a profiled, they are NaN and only their sum 'scene_ridge' is defined. The state's head
    model and beta are not read: with beta > 0 the whole criterion is this value plus alpha beta F_geo (joint.objective).
    'head' and 'head_fit' are 0 (kept for the trace format; the head ridge and fit belong to F_geo)."""
    W, B, pen = state.W, state.B, state.pen
    H, Q = state.H, state.Q
    wc = _wterms(stats, W)
    zero = torch.zeros((), dtype=F64, device=W.device)
    T = stats.trS - wc['trWSW']
    lin = (wc['WdT'] * B).sum() if Q else zero
    quadB = zero
    if Q:
        quadB = torch.einsum('chp,cpq,chq->', B, stats.Qc, B) - (torch.einsum('chp,dhq->cdpq', B, B) * stats.Qt).sum()
    ridge_q = pen.lambda_q * stats.sq if Q else zero
    field_ = pen.lambda_B * field_penalty(B, state.pi) if Q else zero
    F_rest = wc['trWSW'] - 2.0 * lin + quadB + ridge_q + field_
    nan = torch.full((), float('nan'), dtype=F64, device=W.device)
    trSb = wc['trWSbW'] if wc['trWSbW'] is not None else nan
    F = F_rest - trSb
    total = T if float(pen.alpha) == 0.0 else T + pen.alpha * F
    scene = ridge = nan
    if stats.terms and _at_pass(stats, state):
        pt = pass_terms(stats, state, wc)
        scene, ridge = pt['scene'], pt['ridge']
    return dict(total=total, T=T, F=F, F_rest=F_rest, field=field_, head=zero, scene_ridge=F - field_,
                scene=scene, ridge=ridge, trWSW=wc['trWSW'], trWSbW=trSb, linear=-2.0 * lin, quadB=quadB, head_fit=zero,
                ridge_q=ridge_q)


def _at_pass(stats, state):
    """True when the state is the one the pass was run at (W, B, view ridges): there the pass-point terms apply."""
    if state.W is not stats.W_pass and not (state.W.shape == stats.W_pass.shape and torch.equal(state.W, stats.W_pass)):
        return False
    if stats.B_pass is None or state.B.shape != stats.B_pass.shape or not torch.equal(state.B, stats.B_pass):
        return False
    return float(state.pen.lambda_a) == stats.lambda_a and float(state.pen.lambda_q) == stats.lambda_q


def pass_terms(stats, state, wc=None):
    """Directly accumulated pass-point terms of F_visual (no polynomial): scene = A[||y - A_c theta||^2] = tr(W^T S W) -
    2 sum omega theta^T h + sum omega theta^T M theta, ridge = sum omega s theta^T Lambda theta; F_direct adds
    lambda_B R(B). Equal to objective()['F'] at the pass state (a consistency check of Set B). `wc`: W-terms of a basis
    equal to the pass basis (objective passes its own). 'head' is 0 (F_geo is joint.py's)."""
    t = stats.terms
    wc = _wterms(stats, stats.W_pass) if wc is None else wc
    scene = wc['trWSW'] - 2.0 * t['th'] + t['thMth']
    ridge = t['ridge_a'] + t['ridge_q']
    pen = state.pen
    zero = torch.zeros((), dtype=F64, device=state.device)
    field_ = pen.lambda_B * field_penalty(state.B, state.pi) if state.Q else zero
    return dict(scene=scene, ridge=ridge, field=field_, head=zero, F=scene + ridge + field_)


# ============================================================================================================ updates
def _visual_only(state, what):
    """The updates of this module act on T + alpha F_visual (beta = 0). With beta > 0 the criterion is J = T + alpha
    (F_visual + beta F_geo) (amendment §1.1), and a step accepted on its visual part would be accepted on another objective
    (amendment §1.2: "Do not reuse an old solver merely because its own objective decreases"): refused (ValueError);
    joint.py holds the W and B updates against that J."""
    if float(getattr(state.pen, 'beta', 0.0)) != 0.0:
        raise ValueError(f'{what}: beta = {state.pen.beta} is the joint criterion J = T + alpha (F_visual + beta F_geo); '
                         f'this module updates the visual criterion only (joint.py fits the joint one)')


def try_step(state, cand, stats, block, tol=0.0):
    """Accept `cand` only if the directly evaluated objective does not rise (R25; review: no step certified by a
    monotonicity argument alone). Criterion: J for the W block; for the B block J when alpha > 0 and, at alpha = 0,
    F_rest = F + tr(W^T S_b W), which differs from F by a W-only constant (conditional fit, spec §4.2).
    Returns (state, accepted, value_before, value_after)."""
    _visual_only(state, 'try_step')
    key = 'total' if (block == 'W' or state.pen.alpha > 0) else 'F_rest'
    j0 = float(objective(stats, state)[key])
    j1 = float(objective(stats, cand)[key])
    ok = math.isfinite(j1) and j1 <= j0 + tol * abs(j0)
    return (cand if ok else state), ok, j0, j1


def _B_problem(state, stats):
    """Centred whitened B subproblem of the visual criterion (solver 2.1 'B'): coordinates BB_c = sqrt(pi_c) B_c on
    supported cells, psi = sum_cc' tr(BB_c Kt_cc' BB_c'^T) - 2 <BB, E>, Kt_cc' = (delta_cc' Q_c - Qt_cc' + (lambda_B/|edges|)
    L_cc' I) / (sqrt(pi_c) sqrt(pi_c')), E_c = W^T dT_c / sqrt(pi_c); F_visual = psi + terms without B. Returns
    (O, idx, sp, Kt, E), the problem mm_fields iterates on (joint.py adds the terms of beta F_geo to Kt and E)."""
    W, B, pen, pi = state.W, state.B, state.pen, state.pi
    Q = state.Q
    O, idx = centring_basis(pi)
    sp = pi[idx].sqrt()
    n = len(idx)
    Lap, ne = field_laplacian(pi)
    Kt = -stats.Qt[idx][:, idx].clone()
    Kt[torch.arange(n), torch.arange(n)] += stats.Qc[idx]
    if ne and pen.lambda_B:
        Kt += (pen.lambda_B / ne) * Lap[idx][:, idx][:, :, None, None] * torch.eye(Q, dtype=F64, device=W.device)
    Kt = Kt / (sp[:, None] * sp[None, :])[:, :, None, None]
    E = _wterms(stats, W)['WdT'][idx]
    E = E / sp[:, None, None]
    return O, idx, sp, Kt, E


def mm_fields(state, problem, value, iters=1, tol=0.0, rel_stop=0.0):
    """Majorise-minimise iterations for psi(BB) = sum_cc' tr(BB_c Kt_cc' BB_c'^T) - 2 <BB, E> over the centred whitened
    constraint set (problem = (O, idx, sp, Kt, E); solver 2.1 'B'; R28): with ell = lambda_max(Kt), G = ell BB - BB Kt + E,
    BB+ = polar of G restricted to the centred subspace (coordinates of O, so a rank-deficient G cannot leave it);
    B_c = BB_c / sqrt(pi_c). `value(state)` is the directly evaluated objective the fields are fitted against: an iteration
    is accepted only if it does not rise (R25); a rank-deficient proposal is rejected. MM converges linearly at a rate set
    by the spread of Kt, so callers run many cheap iterations; it stops at `iters`, at the first rejection, or when one
    iteration improves by less than rel_stop (relative). Returns (state, any accepted, value before, value after)."""
    O, idx, sp, Kt, E = problem
    H, Q = state.H, state.Q
    j_cur = float(value(state))
    n = len(idx)
    ell = float(torch.linalg.eigvalsh(Kt.permute(0, 2, 1, 3).reshape(n * Q, n * Q)).max().clamp(min=0.0))
    first, any_ok = j_cur, False
    for _ in range(int(iters)):
        BB = state.B[idx] * sp[:, None, None]
        Gm = ell * BB - torch.einsum('dhp,dcpq->chq', BB, Kt) + E
        Gt = torch.einsum('ck,chq->khq', O, Gm).reshape(-1, Q)
        Pq, sv = polar(Gt)
        if float(sv.min()) <= 1e-12 * max(float(sv.max()), 1e-300):
            break
        Bn = torch.zeros_like(state.B)
        Bn[idx] = torch.einsum('ck,khq->chq', O, Pq.reshape(O.shape[1], H, Q)) / sp[:, None, None]
        cand = replace(state, B=Bn)
        j_new = float(value(cand))
        if not (math.isfinite(j_new) and j_new <= j_cur + tol * abs(j_cur)):
            break
        gain = j_cur - j_new
        state, j_cur, any_ok = cand, j_new, True
        if gain <= rel_stop * abs(j_cur):
            break
    return state, any_ok, first, j_cur


def update_B(state, stats, iters=1, tol=0.0, rel_stop=0.0):
    """Majorise-minimise step of the visual criterion on the centred whitened constraint set (solver 2.1 'B'; R28;
    mm_fields on _B_problem). Each iteration is accepted only if the evaluated objective (J; F_rest at alpha = 0) does not
    rise (R25). Returns (state, any accepted, value before, value after)."""
    _visual_only(state, 'update_B')
    key = 'total' if state.pen.alpha > 0 else 'F_rest'
    if state.Q == 0:
        j_cur = float(objective(stats, state)[key])
        return state, False, j_cur, j_cur
    return mm_fields(state, _B_problem(state, stats), lambda s: objective(stats, s)[key], iters, tol, rel_stop)


def update_W(state, stats, tol=0.0):
    """Polar step of the visual criterion, W+ = polar(T_alpha W + alpha N_q), T_alpha = (1 - alpha) S + alpha S_b,
    N_q = sum_c dT_c B_c^T (solver 2.2): monotone for alpha <= 1 because the maximised function is convex; at alpha = 0 it
    is orthogonal iteration toward the PCA of S (K3); for alpha > 1 a shift (alpha - 1) tr(S) W keeps the argument valid.
    Accepted only if the evaluated J does not rise (R25)."""
    _visual_only(state, 'update_W')
    W, B, pen = state.W, state.B, state.pen
    wc = _wterms(stats, W)
    al = float(pen.alpha)
    X = (1.0 - al) * wc['SW']
    if al > 0:
        if wc['SbW'] is None:
            raise ValueError('alpha > 0 needs S_b (fixed.Sb)')
        X = X + al * wc['SbW']
        if state.Q:
            X = X + al * torch.einsum('cdq,chq->dh', stats.dT, B)
    if al > 1:
        X = X + (al - 1.0) * float(stats.trS) * W
    Wn, _ = polar(X)
    return try_step(state, replace(state, W=Wn), stats, 'W', tol)


def stationarity(state, stats, blocks=('W', 'B')):
    """Stationarity residuals of the visual criterion beside the stall rule (R26; solver I14): W: ||G - W sym(W^T G)|| /
    ||G|| with G = T_alpha W + alpha N_q (alpha = 0: S W); B: the same on the centred Stiefel set for X = proj(BB Kt - E).
    The W residual at alpha > 0 needs S_b (fixed.Sb), as the W step does: without it the residual would leave out
    alpha S_b W and alpha N_q, so it is refused (ValueError) rather than reported incomplete."""
    _visual_only(state, 'stationarity')
    W, pen = state.W, state.pen
    al = float(pen.alpha)
    out = {}
    sym = lambda M: 0.5 * (M + M.T)
    if 'W' in blocks:
        wc = _wterms(stats, W)
        Gw = (1.0 - al) * wc['SW']
        if al > 0:
            if wc['SbW'] is None:
                raise ValueError('the W stationarity residual at alpha > 0 needs S_b (fixed.Sb)')
            Gw = Gw + al * wc['SbW']
            if state.Q:
                Gw = Gw + al * torch.einsum('cdq,chq->dh', stats.dT, state.B)
        if al > 1:
            Gw = Gw + (al - 1.0) * float(stats.trS) * W
        out['W'] = float((Gw - W @ sym(W.T @ Gw)).norm() / max(float(Gw.norm()), 1e-300))
    if 'B' in blocks:
        rB = 0.0
        if state.Q:
            O, idx, sp, Kt, E = _B_problem(state, stats)
            BB = state.B[idx] * sp[:, None, None]
            X = torch.einsum('dhp,dcpq->chq', BB, Kt) - E
            Xg = torch.einsum('ck,chq->khq', O, X).reshape(-1, state.Q)
            Bg = torch.einsum('ck,chq->khq', O, BB).reshape(-1, state.Q)
            rB = float((Xg - Bg @ sym(Bg.T @ Xg)).norm() / max(float(Xg.norm()), 1e-300))
        out['B'] = rB
    return out


class Convergence:
    """Registered stall rule (spec §7; CONTRACT convergence_rel, convergence_passes, max_passes; solver I14): converged when
    every tracked series has a relative pass-level improvement (prev - value)/|prev| in [-rise_tol, rel) for `passes`
    consecutive complete passes; 'unconverged' when max_passes is reached first. update() takes J (a float) or a dict of
    series (the first is the trace): at alpha > 0 J; at alpha = 0, where J = T fixes W only and F is fitted conditionally
    (spec §4.2), both T and F (run_passes). A rise beyond rise_tol (relative) is a change, not a stall: at alpha = 0 F rises
    while W still moves, and must not end the trial (a rise of roundoff size is a stall; RISE_TOL). Rises are recorded."""

    def __init__(self, rel=None, passes=None, max_passes=None, rise_tol=None):
        self.rel = float(rel if rel is not None else C.CONTRACT['convergence_rel']['value'])
        self.passes = int(passes if passes is not None else C.CONTRACT['convergence_passes']['value'])
        self.max_passes = int(max_passes if max_passes is not None else C.CONTRACT['max_passes']['value'])
        self.rise_tol = float(RISE_TOL if rise_tol is None else rise_tol)
        self.trace, self.series, self.rises, self.streak, self.status = [], {}, [], 0, 'running'

    def update(self, value):
        vals = {k: float(v) for k, v in value.items()} if isinstance(value, dict) else {'J': float(value)}
        if self.series and set(vals) != set(self.series):
            raise ValueError(f'tracked series changed: {sorted(self.series)} -> {sorted(vals)}')
        if self.trace:
            stall = True
            for k, v in vals.items():
                prev = self.series[k][-1]
                imp = (prev - v) / max(abs(prev), 1e-300)
                if not (-self.rise_tol <= imp < self.rel):
                    stall = False
                if not imp >= -self.rise_tol:
                    self.rises.append(dict(pass_=len(self.trace), series=k, rel_rise=-imp))
            self.streak = self.streak + 1 if stall else 0
        for k, v in vals.items():
            self.series.setdefault(k, []).append(v)
        self.trace.append(next(iter(vals.values())))
        if self.streak >= self.passes:
            self.status = 'converged'
        elif len(self.trace) >= self.max_passes:
            self.status = 'unconverged'
        return self.status

    def state_dict(self):
        return dict(rel=self.rel, passes=self.passes, max_passes=self.max_passes, rise_tol=self.rise_tol,
                    trace=list(self.trace), series={k: list(v) for k, v in self.series.items()},
                    rises=[dict(r) for r in self.rises], streak=self.streak, status=self.status)

    @classmethod
    def from_state_dict(cls, sd):
        c = cls(sd['rel'], sd['passes'], sd['max_passes'], sd.get('rise_tol'))
        c.trace, c.streak, c.status = list(sd['trace']), int(sd['streak']), sd['status']
        c.series = {k: list(v) for k, v in sd.get('series', {'J': sd['trace']}).items()}
        c.rises = [dict(r) for r in sd.get('rises', [])]
        return c


def run_passes(batches, state, shrink='kappa', fixed=None, dense_data=False, max_passes=None, inner=1, b_iters=1,
               update_basis=True, head_method='dense', gemm=None, tracker=None, geo=None, on_pass=None,
               residuals=True):
    """Complete passes of the visual criterion T + alpha F_visual (solver 2.0): data pass (exact visual q, Set B, pass-level
    J), then `inner` cycles of B (MM) and W (polar), each accepted on the evaluated objective (R25). The tracker applies
    the registered stall rule to the pass-level J and, at alpha = 0, to J = T and to the conditional F together
    (Convergence). Each pass row of the log carries every objective term (spec §4.2 "Persist the trace of each objective
    term"), the stationarity residuals of the state the pass was run at (R26; the W residual at alpha > 0 needs S_b) and
    the rise against the last inner value (solver 2.0: J at alpha > 0, F_rest at alpha = 0, where both values share one W
    so the W-only S_b term cancels); step rows record acceptance and the values before and after. `batches` must be
    re-iterable (a list or a callable). `head_method` and `geo` are kept for the signature only: there is no head step
    here (amendment §1.2; geo must be None), a carried head model is left untouched, and a state with beta > 0 is refused
    (joint.py fits J = T + alpha (F_visual + beta F_geo)). Returns (state, log, tracker)."""
    _visual_only(state, 'run_passes')
    src = _reiterable(batches, 'run_passes')
    tracker = tracker or Convergence(max_passes=max_passes)
    log = []
    al0 = float(state.pen.alpha) == 0.0
    chk = 'F_rest' if al0 else 'total'
    last_inner = None
    while tracker.status == 'running':
        stats = pass_stats(src(), state, shrink, geo=geo, fixed=fixed, dense_data=dense_data, gemm=gemm)
        o = objective(stats, state)
        row = dict(pass_=len(tracker.trace), block='pass', value=float(o['total']), check=chk, prev_inner=last_inner,
                   rise=(None if last_inner is None else float(o[chk]) - last_inner),
                   **{k: float(v) for k, v in o.items() if k != 'total'})
        if residuals:
            row['stationarity'] = stationarity(state, stats, ('W', 'B') if (al0 or stats.Sb is not None) else ('B',))
        row['checks'] = dict(stats.meta.get('checks', {}))
        log.append(row)
        for _ in range(int(inner)):
            for block, fn in (('B', lambda s: update_B(s, stats, b_iters)),
                              ('W', lambda s: update_W(s, stats) if update_basis else (s, False, None, None))):
                state, ok, j0, j1 = fn(state)
                log.append(dict(pass_=len(tracker.trace), block=block, accepted=ok, before=j0, after=j1))
        last_inner = float(objective(stats, state)[chk])
        tracker.update(dict(T=float(o['T']), F=float(o['F'])) if al0 else float(o['total']))
        if on_pass is not None:
            on_pass(state, stats, tracker, log)
    return state, log, tracker


# ============================================================================================================ initialisation
def _no_training_f(f, what):
    """The scene coefficients of every training computation are the visual solve (amendment §1.2: "use no query GPS"): the
    `f` slot kept in older signatures accepts only None or its default 'heads', and feeds nothing."""
    if not (f is None or (isinstance(f, str) and f == 'heads')):
        raise ValueError(f'{what}: head predictions do not enter the training view solve (amendment §1.2)')


def _residual_apply(batches, state, shrink, Om, f, gemm):
    """(K Om)_c for the residual-field operator K = sum_i (omega_i/n_i) vec(rho_i) vec(rho_i)^T, rho_ic = y_ic - a_i - B_c q_i
    on E_i with the visual theta_i (solver 2.5; `f` is a kept slot, _no_training_f): t_i = sum_E Om_c^T rho_ic from
    per-token dots with W Om_c and pooled terms, then
    (K Om)_c = W^T[sum_i w_ic x~_ic t_i^T] - sum_i w_ic (a_i + B_c q_i) t_i^T. The per-cell sums are GEMMs against the
    (V, 64 k) block Z = w_ic t_i (no (V, 64, H) intermediate: torch's einsum contracts left to right without opt_einsum)."""
    _no_training_f(f, '_residual_apply')
    dev, D, H, Q = state.device, state.D, state.H, state.Q
    k = Om.shape[2]
    tabs = _tables(state, gemm)
    WOm = torch.einsum('dh,chk->cdk', state.W, Om).contiguous()
    Omcat = Om.permute(1, 0, 2).reshape(H, CELLS * k)
    Omnu = torch.einsum('chk,ch->ck', Om, tabs['nu'])
    OmBq = torch.einsum('chk,chq->qck', Om, state.B).reshape(Q, CELLS * k) if Q else None
    X = torch.zeros(CELLS, D, k, dtype=F64, device=dev)
    R = torch.zeros(CELLS, H, k, dtype=F64, device=dev)
    Rq = torch.zeros(CELLS, Q, k, dtype=F64, device=dev)
    for b in _batch_iter(batches):
        tb = as_torch(b, dev)
        s = shrink_of(shrink, tb)
        r = _solve_views(tb, state, s, None, tabs, gemm, need_a=True)
        a, q, mask = r['a'], r['q'], r['mask']
        V = tb.V
        t = _vsum(tb, _tok_dots(tb, WOm, gemm).to(F64)) - mask @ Omnu
        t = t - torch.einsum('vc,vck->vk', mask, (a @ Omcat).view(V, CELLS, k))
        if Q:
            t = t - torch.einsum('vc,vck->vk', mask, (q @ OmBq).view(V, CELLS, k))
        wv = tb.omega / tb.n_cells
        mw = mask * wv[:, None]
        _tok_scatter(tb, (wv[:, None] * t)[tb.tok_view], X)
        X -= state.mu_c[:, :, None] * (mw.T @ t)[:, None, :]
        Z = (mw[:, :, None] * t[:, None, :]).reshape(V, CELLS * k)            # Z[v, (c, k)] = w_vc t_vk
        R += (a.T @ Z).view(H, CELLS, k).permute(1, 0, 2)                     # sum_v w_vc a_vh t_vk
        if Q:
            Rq += (q.T @ Z).view(Q, CELLS, k).permute(1, 0, 2)                # sum_v w_vc q_vq t_vk
    if Q:
        R += torch.einsum('chq,cqk->chk', state.B, Rq)
    return torch.einsum('dh,cdk->chk', state.W, X) - R


def init_B(batches, state, shrink, Q_new, seed=0, iters=50, tol=1e-6, oversample=8, f='heads', gemm=None):
    """Configuration initialisation by residual position-field PCA inside the current W (spec §4.2; solver 2.5): subspace
    iteration on K with k = (Q_new - Q) + oversample probes from a recorded seed (one data pass per iteration), stopped when
    the leading Ritz values change by less than tol (relative) or after `iters`; the leading Ritz fields are then centred and
    pi-whitened against the existing columns, rank-deficient ones dropped with a count (spec §4.1). New q are 0; a carried
    head model gains zero q-columns. The residual uses the visual theta (`f` is a kept slot, _no_training_f).
    Returns (state, receipt with seed, iterations, Ritz values, dropped)."""
    _no_training_f(f, 'init_B')
    gemm = gemm or GEMM
    dev, H, Q = state.device, state.H, state.Q
    add = int(Q_new) - Q
    if add <= 0:
        return state, dict(added=0)
    src = _reiterable(batches, 'init_B (one data pass per subspace iteration)')
    k = add + int(oversample)
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    Om = torch.randn(CELLS, H, k, generator=gen, dtype=F64).to(dev)
    Om[state.pi <= 0] = 0.0
    Om = torch.linalg.qr(Om.reshape(CELLS * H, k))[0]
    prev, ritz, it, fields = None, None, 0, None
    for it in range(1, int(iters) + 1):
        Y = _residual_apply(src(), state, shrink, Om.reshape(CELLS, H, k), f, gemm).reshape(CELLS * H, k)
        Tm = Om.T @ Y
        ev, Z = torch.linalg.eigh(0.5 * (Tm + Tm.T))
        order = torch.argsort(ev, descending=True)
        ritz, Z = ev[order], Z[:, order]
        fields = (Om @ Z).reshape(CELLS, H, k)                       # Ritz vectors of the current probe
        lead = ritz[:add]
        if prev is not None and float(((lead - prev).abs() / lead.abs().clamp(min=1e-300)).max()) < tol:
            break
        prev = lead
        Om = torch.linalg.qr(Y @ Z)[0]                               # power step in Ritz order
    Bnew, rec = constrain_fields(fields, state.pi, state.B, tol=1e-8)
    Bnew = Bnew[:, :, :add]
    B2 = torch.cat([state.B, Bnew], 2)
    heads = state.heads.insert_columns(state.heads.width, Bnew.shape[2]) if state.heads is not None else None
    return replace(state, B=B2, heads=heads), dict(added=int(Bnew.shape[2]), requested=add, seed=int(seed), iterations=it,
                                                   ritz=ritz.cpu().tolist(), dropped=rec['dropped'], oversample=int(oversample))


def orthonormalise(V, passes=2, tol=1e-14):
    """Householder QR in column order keeping each column's orientation (sign of R's diagonal), so every leading prefix spans
    the same subspace: restores ||V^T V - I|| to rounding (LAPACK evr vectors carry ~1e-11 errors at n = 4,096,
    moments.orthonormalise); a second pass only if still above tol."""
    for _ in range(passes):
        Qm, R = torch.linalg.qr(V)
        sg = torch.sign(torch.diagonal(R))
        sg[sg == 0] = 1.0
        V = Qm * sg
        if V.shape[1] == 0 or float((V.T @ V - torch.eye(V.shape[1], dtype=V.dtype, device=V.device)).abs().max()) <= tol:
            break
    return V


def eigh_top(X, k):
    """Leading k eigenpairs of a symmetric float64 CPU tensor X (eigenvalues descending, (n, k) vectors, re-orthonormalised)
    by LAPACK 'evr' with subset_by_index (scipy): O(n) workspace and n x k vectors; X is destroyed (overwrite_a on its
    F-ordered view, no copy) and only one triangle is read. torch.linalg.eigh calls 'evd', whose workspace (1 + 6n + 2n^2,
    plus a copy and the full n x n vectors) overflows the 32-bit LAPACK integer at n = 32,768 (moments.eig_top;
    sparse_atom_exact_spectrum.py) and costs 3.3 D x D copies."""
    from scipy import linalg as sl
    n = X.shape[0]
    k = min(int(k), n)
    if k <= 0:
        return torch.zeros(0, dtype=F64), torch.zeros(n, 0, dtype=F64)
    A = X.numpy()
    A = A.T if A.flags.c_contiguous else A           # symmetric: the F-ordered view is the same matrix, no copy
    w, V = sl.eigh(A, lower=True, subset_by_index=[n - k, n - 1], driver='evr', overwrite_a=True, check_finite=False)
    w = torch.from_numpy(np.ascontiguousarray(w[::-1]))
    V = torch.from_numpy(np.ascontiguousarray(V[:, ::-1]))
    return w, orthonormalise(V)


def extend_rank(S, W, k, alpha=None, state=None, rel_tol=1e-12):
    """Append the k leading eigenvectors of P_perp S P_perp, P_perp = I - W W^T (R60: literal reading at alpha > 0, so
    alpha is recorded only; solver 2.5); all coordinates eligible. Directions with eigenvalue <= rel_tol tr S are dropped
    and counted (never padded). With `state`, B gains zero rows and U zero a-columns, so predictions are unchanged and J
    drops by (1 - alpha) tr(W_new^T S W_new) at fixed theta. Memory (solver 2.6 "do eigendecompositions on CPU"): the
    operator is assembled once on the host (one D x D float64 buffer, whatever the operator's device), P_perp S P_perp is
    formed in it by in-place rank-H GEMMs (no D x D temporary), and evr computes only the k leading pairs (eigh_top): about
    1 D x D beyond the resident operator, against 5.4 before. Returns W' (INTERFACES), or (state', receipt) with `state`."""
    op = as_op(S)
    dev = W.device
    Wc = W.to('cpu', F64)
    SW = op.mm(W.to(op.device, F64)).to('cpu', F64)
    M = op.to_dense('cpu', copy=True)
    M.addmm_(Wc, SW.T, alpha=-1.0)                    # - W (S W)^T
    M.addmm_(SW, Wc.T, alpha=-1.0)                    # - (S W) W^T
    M.addmm_(Wc @ (Wc.T @ SW), Wc.T)                  # + W (W^T S W) W^T
    ev, new = eigh_top(M, k)
    del M
    keep = ev > rel_tol * float(op.trace())
    ev, new = ev[keep], new[:, keep]
    new = new - Wc @ (Wc.T @ new)
    new = orthonormalise(new)
    new, _ = sign_fix(new)
    W2 = torch.cat([W, new.to(dev, F64)], 1)
    if state is None:
        return W2
    k2 = new.shape[1]
    B2 = torch.cat([state.B, torch.zeros(CELLS, k2, state.Q, dtype=F64, device=W.device)], 1)
    heads = state.heads.insert_columns(state.H, k2) if state.heads is not None else None
    return replace(state, W=W2, B=B2, heads=heads), dict(added=k2, dropped=int((~keep).sum()), eigenvalues=ev.tolist(),
                                                         alpha=alpha, operator='P_perp S P_perp (R60)')


# ============================================================================================================ closed forms
def closed_form_q0(S, S_b, alpha, H, n_eig=None):
    """Q = 0 optimum of the visual criterion (solver 2.4): W* = top-H eigenvectors of T = (1 - alpha) S + alpha S_b(lambda_a)
    (K1); alpha = 0 is the PCA of S (K3; fit stages may load the moments.spectra eigenbasis instead). The geographic
    Q = 0 eigenproblem of the superseded coupling no longer applies (amendment §1.2). J* = tr S - sum_{j <= H} lambda_j(T);
    one call with H = the largest rung gives every rung's J* from the returned eigenvalues (n_eig >= H leading values,
    default H). Signs by the registered rule. T is assembled on the host in one D x D float64 buffer in place (solver 2.6
    "Form T_alpha in place; do eigendecompositions on CPU": the scaled S, then alpha S_b by row blocks) and evr computes
    only the leading pairs (eigh_top): about 1 D x D beyond the resident operands.
    Returns (W* on the operator's device, J*, eigenvalues descending)."""
    op = as_op(S)
    dev = op.device
    T = op.to_dense('cpu', copy=True)
    if alpha > 0:
        if alpha != 1.0:
            T.mul_(1.0 - alpha)
        else:
            T.zero_()
        as_op(S_b).add_to(T, alpha)
    k = int(H) if n_eig is None else max(int(n_eig), int(H))
    ev, V = eigh_top(T, k)
    del T
    W, _ = sign_fix(V[:, :H])
    J = torch.as_tensor(float(op.trace()) - float(ev[:H].sum()), dtype=F64, device=dev)
    return W.to(dev), J, ev.to(dev)


# ============================================================================================================ rotations
def patch_rotation(W, S):
    """Patch directions (spec §8; solver a6): eigendecomposition of cov(y) = W^T S W (cell means of y are zero), descending,
    column signs by the registered rule on the full-atom loadings W R. Returns (R, eigenvalues); apply with rotate_patch."""
    C_ = W.T @ as_op(S).mm(W)
    ev, R = torch.linalg.eigh(0.5 * (C_ + C_.T))
    order = torch.argsort(ev, descending=True)
    ev, R = ev[order], R[:, order]
    _, sgn = sign_fix(W @ R)
    return R * sgn, ev


def rotate_patch(state, R):
    """W -> W R, B_c -> R^T B_c, U_a -> U_a R: every term of J is invariant because the a-ridge is isotropic (solver a6)."""
    heads = state.heads.rotate_a(R, state.H) if state.heads is not None else None
    return replace(state, W=state.W @ R, B=torch.einsum('hk,chq->ckq', R, state.B), heads=heads)


def rotate_theta_patch(theta, R):
    """a -> R^T a (rows), q unchanged."""
    H = R.shape[0]
    return torch.cat([theta[:, :H] @ R, theta[:, H:]], 1)


def axis_fields(state, V, cells=None):
    """Scene-axis fields W A_c V (spec §8): (len(cells), D, K) atom effects of each axis at each original cell."""
    cells = torch.arange(CELLS, device=state.device) if cells is None else cells
    H = state.H
    Va, Vq = V[:H], V[H:]
    inner = Va[None] + (torch.einsum('chq,qk->chk', state.B[cells], Vq) if state.Q else 0.0)
    return torch.einsum('dh,chk->cdk', state.W, inner)


class SceneMoments:
    """Streaming capture-weighted moments of visual-only theta over the training stream (spec §8; solver a7): sums of
    omega (theta - c) and omega (theta - c)(theta - c)^T in float64, shifted by the first batch's weighted mean c so the
    one-pass covariance does not cancel. Checkpointable; finalize gives (V, d, m) exactly as scene_rotation."""

    def __init__(self):
        self.c = self.s1 = self.s2 = None
        self.sw = 0.0

    def add(self, theta, omega):
        th, w = theta.to(F64), omega.to(theta.device, F64)
        if self.c is None:
            self.c = (w @ th) / w.sum()
            self.s1 = torch.zeros_like(self.c)
            self.s2 = torch.zeros(th.shape[1], th.shape[1], dtype=F64, device=th.device)
        X = th - self.c
        self.sw += float(w.sum())
        self.s1 += w @ X
        self.s2 += X.T @ (w[:, None] * X)
        return self

    def finalize(self, state, elem_chunk=1 << 26):
        """(V, d, m) as scene_rotation; `state` (W, B) is required by the registered sign rule (scene_signs)."""
        mc = self.s1 / self.sw
        Cm = self.s2 / self.sw - torch.outer(mc, mc)
        d, V = torch.linalg.eigh(0.5 * (Cm + Cm.T))
        order = torch.argsort(d, descending=True)
        d, V = d[order], V[:, order]
        return scene_signs(V, state, elem_chunk), d, self.c + mc

    def state_dict(self):
        return dict(c=None if self.c is None else self.c.cpu(), s1=None if self.s1 is None else self.s1.cpu(),
                    s2=None if self.s2 is None else self.s2.cpu(), sw=self.sw)

    def load_state_dict(self, sd, device=None):
        self.c, self.s1, self.s2 = [None if sd[k] is None else sd[k].to(device) for k in ('c', 's1', 's2')]
        self.sw = float(sd['sw'])
        return self


def scene_signs(V, state, elem_chunk=1 << 26):
    """Registered sign rule for scene axes (spec §8; CONTRACT sign_rule 'largest_abs_field_loading_positive'): the largest
    absolute loading of the field W A_c V[:, j] over all 64 cells and all atoms is made positive (cell-major scan, first
    entry on ties). The rule needs the model's W and B: without `state` it cannot be applied and is refused (ValueError),
    as an unimplemented sign rule is (no coefficient fallback: a different rule would freeze other signs, R19). Memory
    bounded by elem_chunk (D x axes per GEMM)."""
    if state is None:
        raise ValueError('the registered scene-axis sign rule (largest absolute field loading positive) needs the state '
                         '(W, B): call scene_rotation(theta, omega, state)')
    K = V.shape[1]
    best = torch.zeros(K, dtype=F64, device=V.device)
    sgn = torch.ones(K, dtype=F64, device=V.device)
    step = max(1, int(elem_chunk) // max(1, state.D))
    for c in range(CELLS):
        for j0 in range(0, K, step):
            Fc = axis_fields(state, V[:, j0:j0 + step], torch.tensor([c], device=V.device))[0]      # (D, chunk)
            i = Fc.abs().argmax(0)
            val = Fc[i, torch.arange(Fc.shape[1], device=V.device)]
            upd = val.abs() > best[j0:j0 + step]
            best[j0:j0 + step] = torch.where(upd, val.abs(), best[j0:j0 + step])
            sgn[j0:j0 + step] = torch.where(upd, torch.where(val < 0, -1.0, 1.0).to(F64), sgn[j0:j0 + step])
    return V * sgn


def scene_rotation(theta, omega, state, elem_chunk=1 << 26):
    """Mixed scene axes (spec §8; solver a7): capture-weighted mean m = C[theta] and covariance C = C[(theta-m)(theta-m)^T]
    of visual-only theta (weights normalised over the given views), C = V diag(d) V^T descending; z = V^T (theta - m) is
    computed from theta, never re-estimated in rotated coordinates; signs by scene_signs, which needs the state (W, B).
    For the full training stream use SceneMoments batch by batch. Returns (V, d, m)."""
    return SceneMoments().add(theta, omega).finalize(state, elem_chunk)


def scene_scores(theta, V, m):
    """z_i = V^T (theta_i - m) (spec §8)."""
    return (theta - m) @ V


# ============================================================================================================ diagnostics
def mask_diagnostics(bits, state, shrink='kappa', V=None, rank_tol=1e-9, energy_tol=1e-12, chunk=2048):
    """Mask-only diagnostics of the regularised view solve (spec §5 'save at least'; solver 2.7; review §8, I10), per view,
    from the footprint and the model only (no tokens). With d = 1 + s lambda_a and S_E = C_B + s lambda_q I - Gamma/d:
      eig(M + s Lambda) = {d (multiplicity H-Q)} U eig([[d I, Gamma^1/2], [Gamma^1/2, C_B + s lambda_q I]]) -> condition number;
      rank(M) = H + rank(C_B - Gamma);  leverage = tr((M + s Lambda)^-1 M) = H/d + Q - (s lambda_a/d^2) tr(S_E^-1 Gamma)
      - s lambda_q tr(S_E^-1);  per axis v_j (columns of V, default identity), t = Bbar^T v_a, y = S_E^-1(lambda_q v_q -
      (lambda_a/d) t): leverage_j = 1 - s[(lambda_a ||v_a||^2 - t^T y)/d + v_q^T y] (sum_j = leverage), observed energy
      e_j = mean_E ||v_a + B_c v_q||^2 = v_j^T M v_j, reference-support share sum_E pi_c ||v_a + B_c v_q||^2, unidentified
      part = squared norm of the projection of v_j on null(M) = {[-Bbar u; u] : u in null(C_B - Gamma)}.
    `shrink`: 'kappa' (64/n), a number or a (V,) array. Per-view work is O(64^2 Q^2 + Q^2 (H+Q)) and no (H+Q)^2 or
    (64, H, H+Q) array is formed; views are processed in chunks whose (chunk, Q, H+Q) temporaries stay near 2^25 elements."""
    dev, H, Q = state.device, state.H, state.Q
    mask = bits_to_mask(bits, dev)
    n = mask.sum(1)
    if isinstance(shrink, str) and shrink == 'kappa':
        s = KAPPA / n
    elif isinstance(shrink, (int, float)):
        s = torch.full_like(n, float(shrink))
    else:
        s = torch.as_tensor(shrink).to(dev, F64)
    la, lq = float(state.pen.lambda_a), float(state.pen.lambda_q)
    K = H + Q
    Vr = torch.eye(K, dtype=F64, device=dev) if V is None else V.to(dev, F64)
    va, vq = Vr[:H], Vr[H:]
    d = 1.0 + s * la
    Nv = mask.shape[0]
    out = dict(n_cells=n, cond=torch.empty(Nv, dtype=F64, device=dev), rank=torch.empty(Nv, dtype=torch.int64, device=dev),
               leverage=torch.empty(Nv, dtype=F64, device=dev), axis_leverage=torch.empty(Nv, K, dtype=F64, device=dev),
               energy=torch.empty(Nv, K, dtype=F64, device=dev), ref_share=torch.empty(Nv, K, dtype=F64, device=dev),
               unidentified=torch.zeros(Nv, K, dtype=F64, device=dev))
    va2 = (va ** 2).sum(0)
    if Q == 0:
        out['cond'][:] = 1.0
        out['rank'][:] = H
        out['leverage'] = H / d
        out['axis_leverage'] = 1.0 - (s * la / d)[:, None] * va2[None, :]
        out['energy'] = va2[None, :].expand(Nv, K).clone()
        out['ref_share'] = (mask @ state.pi)[:, None] * va2[None, :]
    else:
        B = state.B
        Kt = torch.einsum('chp,dhq->cdpq', B, B)
        Kd = torch.diagonal(Kt, dim1=0, dim2=1).permute(2, 0, 1).contiguous()
        Theta = torch.einsum('chq,hj->cqj', B, va)                                   # B_c^T V_a (64, Q, K)
        # eps_cj = ||v_a + B_c v_q||^2 = ||v_a||^2 + 2 (B_c^T v_a).v_q + v_q^T (B_c^T B_c) v_q, without a (64, H, K) array
        eps = va2[None, :] + 2.0 * (Theta * vq[None]).sum(1) + torch.einsum('cqp,qj,pj->cj', Kd, vq, vq)
        chunk = max(1, min(int(chunk), (1 << 25) // max(1, Q * K)))
        mu_u, inv = unique_masks(mask)
        CBu, Gu = mask_mats(mu_u, Kt, Kd)
        I = torch.eye(Q, dtype=F64, device=dev)
        for a in range(0, Nv, chunk):
            sl = slice(a, min(Nv, a + chunk))
            m_, s_, d_ = mask[sl], s[sl], d[sl]
            CB, Gm = CBu[inv[sl]], Gu[inv[sl]]
            Sm = CB + (s_ * lq)[:, None, None] * I - Gm / d_[:, None, None]
            gev, gU = torch.linalg.eigh(Gm)
            Gh = gU @ torch.diag_embed(gev.clamp(min=0.0).sqrt()) @ gU.transpose(1, 2)
            if H >= Q:
                big = torch.cat([torch.cat([d_[:, None, None] * I, Gh], 2), torch.cat([Gh, CB + (s_ * lq)[:, None, None] * I], 2)], 1)
                ev = torch.linalg.eigvalsh(big)
                lo, hi = ev[:, 0], ev[:, -1]
                if H > Q:
                    lo, hi = torch.minimum(lo, d_), torch.maximum(hi, d_)
            else:
                Mfull = _dense_M(m_, state)
                ev = torch.linalg.eigvalsh(Mfull + torch.diag_embed(s_[:, None] * state.pen.lam(H, Q, dev)))
                lo, hi = ev[:, 0], ev[:, -1]
            out['cond'][sl] = hi / lo
            cev, cU = torch.linalg.eigh(CB - Gm)
            thr = rank_tol * torch.linalg.eigvalsh(CB)[:, -1].clamp(min=1.0)
            null = cev <= thr[:, None]
            out['rank'][sl] = H + (~null).sum(1)
            L, info = torch.linalg.cholesky_ex(Sm)
            Sinv = torch.cholesky_inverse(L) if not bool((info != 0).any()) else torch.linalg.pinv(Sm, hermitian=True)
            out['leverage'][sl] = H / d_ + Q - (s_ * la / d_ ** 2) * torch.einsum('vpq,vqp->v', Sinv, Gm) \
                - s_ * lq * torch.diagonal(Sinv, dim1=1, dim2=2).sum(1)
            mn = m_ / m_.sum(1, keepdim=True)
            t = torch.einsum('vc,cqj->vqj', mn, Theta)
            y = Sinv @ (lq * vq[None] - (la / d_)[:, None, None] * t)
            out['axis_leverage'][sl] = 1.0 - s_[:, None] * ((la * va2[None] - (t * y).sum(1)) / d_[:, None] + (vq[None] * y).sum(1))
            out['energy'][sl] = mn @ eps
            out['ref_share'][sl] = m_ @ (state.pi[:, None] * eps)
            if bool(null.any()):
                Ut = cU * null[:, None, :].to(F64)
                c = Ut.transpose(1, 2) @ (vq[None] - t)
                Gn = Ut.transpose(1, 2) @ (I + Gm) @ Ut + torch.diag_embed((~null).to(F64))
                out['unidentified'][sl] = (c * torch.linalg.solve(Gn, c)).sum(1)
    out['log_cond'] = torch.log(out['cond'])
    out['zero_energy'] = out['energy'] <= energy_tol
    return out


def extrapolated_cells(bits, pi):
    """Per view, the number of usable cells never observed in training (pi_c = 0): no learned positional effect there,
    mu and B_c = 0 are used and the score is marked as extrapolating (spec §4.1; ids §3 stored outputs)."""
    mask = bits_to_mask(bits, pi.device)
    return (mask * (pi <= 0).to(F64)[None, :]).sum(1).to(torch.int64)


def _dense_M(mask, state):
    """(V, H+Q, H+Q) M_i = mean_E A_c^T A_c (dense reference)."""
    A = _A_cells(state.B, state.H)
    AtA = torch.einsum('chj,chk->cjk', A, A)
    K = A.shape[2]
    return (mask @ AtA.reshape(CELLS, -1)).view(mask.shape[0], K, K) / mask.sum(1)[:, None, None]


# ============================================================================================================ evaluation
def token_sq_error(tb, mu_c, W, z, WtW=None):
    """Per-token ||x_t - mu_c - W z_t||^2 by the sparse identity ||x||^2 - 2 x.m - 2 (x W).z + ||m||^2 + 2 (m W).z +
    z^T (W^T W) z (handoff identity; WtW defaults to the identity of an orthonormal W). Inactive atoms of x enter through the
    dense prediction norm; tokens are never densified."""
    xx = _tok_sq(tb)
    xm = _tok_rowdot(tb, mu_c)
    mm = (mu_c ** 2).sum(1)[tb.tok_cell]
    xW = _tok_dots(tb, W, F64, cell=False)
    mW = (mu_c @ W)[tb.tok_cell]
    zz = (z * z).sum(1) if WtW is None else (z * (z @ WtW)).sum(1)
    return xx - 2.0 * xm - 2.0 * (xW * z).sum(1) + mm + 2.0 * (mW * z).sum(1) + zz


def token_T_losses(tb, W, mu_c, mu=None, cuts=None, gemm=None):
    """T per view (spec §6 table; ids §3): t_i = mean_E ||x - mu_c - W W^T (x - mu_c)||^2 = mean_E (||x~||^2 - ||W^T x~||^2)
    for orthonormal W (the dense norms carry the inactive atoms), d1_i = mean_E ||x - mu_c||^2 and, with mu, d0_i =
    mean_E ||x - mu||^2; mu_c and mu are the fit stream's. cuts: t for the leading-k sub-bases in column order (H-cuts in
    eigen-order, solver 2.3), (V, len(cuts)), 0 <= k <= H (k = 0: no basis, t = d1); others are refused. Per-token
    H-projections are formed in token chunks (the only metric needing them)."""
    gemm = gemm or GEMM
    tb = as_torch(tb, W.device)
    xx = _tok_sq(tb)
    xt2 = xx - 2.0 * _tok_rowdot(tb, mu_c) + (mu_c ** 2).sum(1)[tb.tok_cell]
    nu = mu_c @ W
    cuts_t = None if cuts is None else torch.as_tensor(cuts, dtype=torch.int64, device=W.device).reshape(-1)
    if cuts_t is not None and cuts_t.numel() and (int(cuts_t.min()) < 0 or int(cuts_t.max()) > W.shape[1]):
        raise ValueError(f'H-cuts must lie in [0, {W.shape[1]}] (0 = no basis: t = d1), got {cuts}')
    t_tok = torch.empty((tb.T,) if cuts is None else (tb.T, len(cuts_t)), dtype=F64, device=W.device)
    for t0 in range(0, tb.T, TOK_CHUNK):
        t1 = min(tb.T, t0 + TOK_CHUNK)
        y = _tok_dots(tb, W, gemm, cell=False, t0=t0, t1=t1).to(F64) - nu[tb.tok_cell[t0:t1]]
        y2 = y * y
        if cuts_t is None:
            t_tok[t0:t1] = xt2[t0:t1] - y2.sum(1)
        else:                                           # leading-k sums with a zero column for k = 0
            cs = torch.cat([torch.zeros(t1 - t0, 1, dtype=F64, device=W.device), torch.cumsum(y2, 1)], 1)
            t_tok[t0:t1] = xt2[t0:t1, None] - cs[:, cuts_t]
    n = tb.n_cells
    out = dict(t=_vsum(tb, t_tok) / (n if cuts is None else n[:, None]), d1=_vsum(tb, xt2) / n, n=n)
    if mu is not None:
        xmu = _tok_dots(tb, mu[:, None], F64, cell=False)[:, 0]
        out['d0'] = _vsum(tb, xx - 2.0 * xmu + (mu ** 2).sum()) / n
    return out


def view_pred_sqerr(tb, state, theta, gemm=None):
    """Per-view sums over the batch's tokens of ||x - mu_c - W A_c theta_i||^2 (err) and ||x - mu_c||^2 (d1), by the sparse
    identity with W orthonormal: pooled H-projections plus per-token Q-dots; nothing H-dimensional per token (solver 2.3)."""
    gemm = gemm or GEMM
    tb = as_torch(tb, state.device)
    H, Q, D = state.H, state.Q, state.D
    tabs = _tables(state, gemm)
    xt2 = _tok_sq(tb) - 2.0 * _tok_rowdot(tb, state.mu_c) + (state.mu_c ** 2).sum(1)[tb.tok_cell]
    d1 = _vsum(tb, xt2)
    mask = token_mask(tb)
    n = tb.n_cells
    a, q = theta[:, :H], theta[:, H:]
    P = pooled(tb, D, gemm)
    xa = n * ((P @ tabs['Wg']).to(F64) * a).sum(1)
    nua = ((mask @ tabs['nu']) * a).sum(1)
    err = d1 - 2.0 * (xa - nua) + n * (a * a).sum(1)
    if Q:
        xq = (_vsum(tb, _tok_dots(tb, tabs['WB'], gemm).to(F64)) * q).sum(1)
        nuq = ((mask @ tabs['bnu']) * q).sum(1)
        aBq = torch.einsum('vc,vcq,vq->v', mask, (a @ tabs['Bcat']).view(tb.V, CELLS, Q), q)
        qKq = torch.einsum('vc,cpq,vp,vq->v', mask, tabs['Kd'], q, q)
        err = err - 2.0 * (xq - nuq) + 2.0 * aBq + qKq
    return dict(err=err, d1=d1, n=n)


def S_task_losses(tb, state, query_bits, shrink='kappa', gemm=None):
    """S per view (spec §6; ids §3; R10, R52): theta_i inferred from the context cells C_i = E_i minus Q_i only, f = 0, with
    shrink 64/|C_i| by default ('kappa' on the context batch); s_i = mean_{Q_i} ||x - mu_c - W A_c theta_i||^2 (r = 0 at the
    query cells), s0_i = mean_{Q_i} ||x - mu_c||^2. Views without a task (empty query or context, e.g. |E_i| < 2) get NaN
    and eligible = False; their mass is reported by the caller."""
    tb = as_torch(tb, state.device)
    if not isinstance(query_bits, torch.Tensor):
        query_bits = torch.as_tensor(np.ascontiguousarray(np.asarray(query_bits, dtype=np.uint64)).view(np.int64))
    qb = query_bits.to(tb.device, torch.int64)
    inq = ((qb[tb.tok_view] >> tb.tok_cell) & 1).to(torch.bool)
    nq = torch.bincount(tb.tok_view[inq], minlength=tb.V).to(F64)
    nc = tb.n_cells - nq
    elig = (nq >= 1) & (nc >= 1)
    out = dict(s=torch.full((tb.V,), float('nan'), dtype=F64, device=tb.device), eligible=elig, n_query=nq, n_context=nc)
    out['s0'] = out['s'].clone()
    if not bool(elig.any()):
        return out
    ctx, vc = subset_tokens(tb, (~inq) & elig[tb.tok_view])
    qry, vq = subset_tokens(tb, inq & elig[tb.tok_view])
    assert torch.equal(vc, vq), 'context and query views must coincide'
    theta = view_solve(ctx, state, shrink, None, gemm)
    r = view_pred_sqerr(qry, state, theta, gemm)
    out['s'][vq] = r['err'] / r['n']
    out['s0'][vq] = r['d1'] / r['n']
    out['theta'] = theta
    out['views'] = vq
    return out


def G_inputs(tb, state, gemm=None):
    """Stored per-view inputs of G (ids §3): d1_i = mean_E ||x - mu_c||^2, h_i = mean_E A_c^T y_ic = [ybar_i; h^q_i], bits.
    With them G of any head is token-free (G_losses)."""
    gemm = gemm or GEMM
    tb = as_torch(tb, state.device)
    tabs = _tables(state, gemm)
    mask = token_mask(tb)
    n = tb.n_cells
    P = pooled(tb, state.D, gemm)
    ybar = (P @ tabs['Wg']).to(F64) - (mask / n[:, None]) @ tabs['nu']
    h = ybar
    if state.Q:
        hq = (_vsum(tb, _tok_dots(tb, tabs['WB'], gemm).to(F64)) - mask @ tabs['bnu']) / n[:, None]
        h = torch.cat([ybar, hq], 1)
    xt2 = _tok_sq(tb) - 2.0 * _tok_rowdot(tb, state.mu_c) + (state.mu_c ** 2).sum(1)[tb.tok_cell]
    return dict(d1=_vsum(tb, xt2) / n, h=h, bits=mask_to_bits(mask), n=n)


def G_losses(inputs, state, f):
    """g_i = mean_E ||x - mu_c - W A_c f(s_p)||^2 = d1_i - 2 h_i^T f + f^T M_i f (ids §3; W orthonormal), with
    f^T M_i f = ||f_a||^2 + 2 f_a^T Bbar_i f_q + f_q^T C_B,i f_q from the footprint: no target tokens and no tokens at all
    once (d1, h, bits) are stored. f = 0 gives control (a), g = d1."""
    H, Q = state.H, state.Q
    f = torch.as_tensor(f).to(state.device, F64)
    mask = bits_to_mask(inputs['bits'], state.device)
    mn = mask / mask.sum(1, keepdim=True)
    fa, fq = f[:, :H], f[:, H:]
    quad = (fa * fa).sum(1)
    if Q:
        Bcat = state.B.permute(1, 0, 2).reshape(H, CELLS * Q)
        quad = quad + 2.0 * torch.einsum('vc,vcq,vq->v', mn, (fa @ Bcat).view(-1, CELLS, Q), fq)
        Kd = torch.einsum('chp,chq->cpq', state.B, state.B)
        quad = quad + torch.einsum('vc,cpq,vp,vq->v', mn, Kd, fq, fq)
    return inputs['d1'] - 2.0 * (inputs['h'] * f).sum(1) + quad


def truncated_scene_losses(inputs, state, theta, V, m, ks):
    """Observed-cell losses of truncated scene reconstructions in the frozen axis order (spec §8 coverage accounting):
    theta_k = m + V[:, :k] z[:, :k] with z = V^T (theta - m), per view mean_E ||x - mu_c - W A_c theta_k||^2 for each k in
    ks (k = 0: the mean scene m), token-free through G_losses (the identity holds for any coefficient vector). Successive
    deltas, their order and any negative delta are reported by the caller. Returns (V, len(ks))."""
    z = scene_scores(theta, V, m)
    return torch.stack([G_losses(inputs, state, m + z[:, :k] @ V[:, :k].T) for k in ks], 1)


# ============================================================================================================ references
def _profile_a_dense(tb, state, s, q, y):
    H = state.H
    n = tb.n_cells
    ybar = _vsum(tb, y) / n[:, None]
    Bq = torch.einsum('vc,chq,vq->vh', token_mask(tb) / n[:, None], state.B, q) if state.Q else 0.0
    return torch.cat([(ybar - Bq) / (1.0 + s * state.pen.lambda_a)[:, None], q], 1)


def objective_direct(batches, state, shrink='kappa', f='heads', theta=None, q=None, per_view=False):
    """Token-level J of amendment §1.1, the reference of every statistics identity (solver 2.8; checks only): dense tokens,
      T = A[||x~ - W W^T x~||^2] computed directly (no orthonormality assumed),
      F_visual = A[||y - A_c theta||^2] + C[s_i theta_i^T Lambda theta_i] + lambda_B R(B), theta the visual solve,
      F_geo = C[delta_i mean_E ||y - A_c f_i||^2] + lambda_f sum_b ||U_b||^2 (C[delta_i L_i(f(s_i))]: the observed field
      predicted from the coordinate with no target token and no theta),
      J = T + alpha (F_visual + beta F_geo)   (J = T at alpha = 0).
    theta: exact dense visual solve (default), fixed per batch (`theta`, list or callable(tb, b); Set A reference), or
    fixed q with a profiled (`q`; Set B reference); never a function of f. f: 'heads' -> the carried head model (no
    geographic term without one); None -> no geographic term; a callable(tb) or per-batch (V, H+Q) arrays are taken as
    the prediction (penalty 0). delta_i = 1 where the batch coordinate is finite (all views when an explicit f comes
    with a batch without coordinates): a missing coordinate keeps its whole visual loss and has a zero geographic term
    (R55), its mass not reassigned. Returns total, T, F (= F_visual + beta F_geo), F_visual, F_geo, scene, ridge, field,
    head (lambda_f ||U||^2), geo_fit (C[delta L(f)]), geo_mass (C[delta]) and, with per_view, per-batch view records."""
    W, pen, dev = state.W, state.pen, state.device
    H, Q = state.H, state.Q
    A = _A_cells(state.B, H)
    z = lambda: torch.zeros((), dtype=F64, device=dev)
    acc = dict(T=z(), scene=z(), ridge_a=z(), ridge_q=z(), geo=z(), gmass=z())
    views = []
    explicit = not (f is None or (isinstance(f, str) and f == 'heads'))
    for b_i, b in enumerate(_batch_iter(batches)):
        tb = as_torch(b, dev)
        s = shrink_of(shrink, tb)
        if explicit and not callable(f) and isinstance(f, (list, tuple)):
            fv = torch.as_tensor(f[b_i]).to(dev, F64)
        else:
            fv = f_of(tb, state, f)
        Xt = dense_tokens(tb, state.D) - state.mu_c[tb.tok_cell]
        y = Xt @ W
        w = (tb.omega / tb.n_cells)[tb.tok_view]
        proj = ((Xt - y @ W.T) ** 2).sum(1)
        if theta is not None:
            th = theta(tb, b_i) if callable(theta) else theta[b_i]
        elif q is not None:
            th = _profile_a_dense(tb, state, s, q(tb, b_i) if callable(q) else q[b_i], y)
        else:
            th = view_solve_dense(tb, state, s, None)
        th = torch.as_tensor(th).to(dev, F64)
        scene = ((y - torch.einsum('thk,tk->th', A[tb.tok_cell], th[tb.tok_view])) ** 2).sum(1)
        ra = s * pen.lambda_a * (th[:, :H] ** 2).sum(1)
        rq = s * pen.lambda_q * (th[:, H:] ** 2).sum(1)
        acc['T'] += (w * proj).sum()
        acc['scene'] += (w * scene).sum()
        acc['ridge_a'] += (tb.omega * ra).sum()
        acc['ridge_q'] += (tb.omega * rq).sum()
        n = tb.n_cells
        geo_v = delta = None
        if fv is not None:
            delta = known_coords(tb) if tb.coords is not None else torch.ones(tb.V, dtype=torch.bool, device=dev)
            geo_tok = ((y - torch.einsum('thk,tk->th', A[tb.tok_cell], fv[tb.tok_view])) ** 2).sum(1)
            geo_v = _vsum(tb, geo_tok) / n
            acc['geo'] += (tb.omega * delta.to(F64) * geo_v).sum()
            acc['gmass'] += (tb.omega * delta.to(F64)).sum()
        if per_view:
            views.append(dict(t=_vsum(tb, proj) / n, scene=_vsum(tb, scene) / n, ridge=ra + rq, theta=th, f=fv, geo=geo_v,
                              delta=delta))
    field_ = pen.lambda_B * field_penalty(state.B, state.pi) if Q else z()
    head = pen.lambda_f * state.heads.penalty() if (state.heads is not None and not explicit and f is not None) else z()
    F_visual = acc['scene'] + acc['ridge_a'] + acc['ridge_q'] + field_
    F_geo = acc['geo'] + head
    F = F_visual + float(pen.beta) * F_geo
    return dict(total=acc['T'] + pen.alpha * F, T=acc['T'], F=F, F_visual=F_visual, F_geo=F_geo, scene=acc['scene'],
                ridge=acc['ridge_a'] + acc['ridge_q'], field=field_, head=head, geo_fit=acc['geo'], geo_mass=acc['gmass'],
                views=views)


@dataclass
class StatsA:
    """Set A of the visual criterion (solver 2.1; the literal fixed-coefficient reading, a reference): at fixed theta,
    N_a = sum omega p~ a^T, T_c = sum_i w_ic x~_ic q_i^T, R_c = sum_i w_ic a_i q_i^T, Q_c, s_aa = sum omega ||a||^2,
    P_theta = sum omega s theta^T Lambda theta, with S and tr S."""
    S: SymOp
    trS: torch.Tensor
    Na: torch.Tensor
    Tc: torch.Tensor
    Rc: torch.Tensor
    Qc: torch.Tensor
    saa: torch.Tensor
    Ptheta: torch.Tensor


def setA_stats(batches, state, shrink='kappa', theta=None, fixed=None, gemm=None):
    """Accumulate Set A at fixed theta (default: the exact visual view solve at the given state). Without `fixed`, S comes
    from fixed_dense (two more passes, so the batches must be re-iterable)."""
    src = _reiterable(batches, 'setA_stats') if fixed is None else (lambda: _batch_iter(batches))
    dev, D, H, Q = state.device, state.D, state.H, state.Q
    z = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
    Na, Tc, Rc, Qc, saa, Pt_ = z(D, H), z(CELLS, D, Q), z(CELLS, H, Q), z(CELLS, Q, Q), z(()), z(())
    lam = state.pen.lam(H, Q, dev)
    for b_i, b in enumerate(src()):
        tb = as_torch(b, dev)
        s = shrink_of(shrink, tb)
        if theta is None:
            th = view_solve(tb, state, s, None, gemm or F64)
        else:
            th = torch.as_tensor(theta(tb, b_i) if callable(theta) else theta[b_i]).to(dev, F64)
        a, q = th[:, :H], th[:, H:]
        om, n = tb.omega, tb.n_cells
        mask = token_mask(tb)
        mn = mask / n[:, None]
        mw = mask * (om / n)[:, None]
        Pt = pooled(tb, D, F64) - mn @ state.mu_c
        Na += Pt.T @ (om[:, None] * a)
        if Q:
            _tok_scatter(tb, ((om / n)[:, None] * q)[tb.tok_view], Tc)
            Tc -= state.mu_c[:, :, None] * (mw.T @ q)[:, None, :]
            Zq = (mw[:, :, None] * q[:, None, :]).reshape(tb.V, CELLS * Q)          # no (V, 64, H) intermediate
            Rc += (a.T @ Zq).view(H, CELLS, Q).permute(1, 0, 2)
            Qc += (q.T @ Zq).view(Q, CELLS, Q).permute(1, 0, 2)
        saa += (om * (a * a).sum(1)).sum()
        Pt_ += (om * s * (th * th * lam).sum(1)).sum()
    if fixed is None:
        fixed = fixed_dense(src, state.mu_c)
    return StatsA(S=fixed.S, trS=fixed.trS, Na=Na, Tc=Tc, Rc=Rc, Qc=Qc, saa=saa, Ptheta=Pt_)


def setA_N(sA, state):
    """N = N_a + sum_c T_c B_c^T (Set A); equals S_b W + sum_c dT_c B_c^T at the pass point (solver 2.1)."""
    N = sA.Na
    if state.Q:
        N = N + torch.einsum('cdq,chq->dh', sA.Tc, state.B)
    return N


def objective_setA(sA, state):
    """T + alpha F_visual at fixed theta (Set A): tr S - (1-alpha) tr(W^T S W) - 2 alpha tr(W^T N) + alpha[s_aa + 2 sum_c
    <B_c, R_c> + sum_c tr(B_c Q_c B_c^T)] + alpha P_theta + alpha lambda_B R(B) (solver 2.1). Returns dict(total, T, F)."""
    W, B, pen = state.W, state.B, state.pen
    H, Q = state.H, state.Q
    trWSW = (W * sA.S.mm(W)).sum()
    T = sA.trS - trWSW
    F = trWSW - 2.0 * (W * setA_N(sA, state)).sum() + sA.saa + sA.Ptheta
    if Q:
        F = F + 2.0 * (B * sA.Rc).sum() + torch.einsum('chp,cpq,chq->', B, sA.Qc, B) + pen.lambda_B * field_penalty(B, state.pi)
    return dict(total=T + pen.alpha * F, T=T, F=F)


def polar_setA(sA, state):
    """W+ = polar((1 - alpha) S W + alpha N) at fixed theta (solver 2.2); at alpha = 1 it attains max tr(W^T N) = ||N||_* (K4)."""
    al = float(state.pen.alpha)
    X = (1.0 - al) * sA.S.mm(state.W) + al * setA_N(sA, state)
    return polar(X)[0]


# ============================================================================================================ checkpoints
HEAD_LOADERS = {}                       # kind -> loader(state dict, device) of a head model (State.heads protocol)
HEAD_MODULES = ('geo', 'geo_heads')     # modules of this package holding a HEAD_LOADERS dict (looked up on first use)


def register_heads(kind, loader):
    """Register the loader of a head model's state dict ('kind' key) for load_checkpoint / state_from_dict."""
    HEAD_LOADERS[str(kind)] = loader


def _load_heads(sd, device):
    """A carried head model from its state dict: the loader registered under sd['kind'] ('bank', geo.HeadBank, when the
    key is absent), looked up in this module's registry, then in the HEAD_LOADERS of geo.py and geo_heads.py."""
    if sd is None:
        return None
    kind = sd.get('kind', 'bank')
    if kind not in HEAD_LOADERS:
        for name in HEAD_MODULES:
            try:
                mod = importlib.import_module(f'.{name}', __package__)
            except ImportError:
                continue
            for k, fn in getattr(mod, 'HEAD_LOADERS', {}).items():
                HEAD_LOADERS.setdefault(str(k), fn)
            if name == 'geo' and hasattr(mod, 'HeadBank'):
                HEAD_LOADERS.setdefault('bank', mod.HeadBank.from_state_dict)
    if kind not in HEAD_LOADERS:
        raise ValueError(f'no loader is registered for the head model kind {kind!r}')
    return HEAD_LOADERS[kind](sd, device)


def state_dict(state):
    return dict(W=state.W.cpu(), B=state.B.cpu(), mu_c=state.mu_c.cpu(), mu=state.mu.cpu(), pi=state.pi.cpu(),
                pen=asdict(state.pen), heads=None if state.heads is None else state.heads.state_dict())


def state_from_dict(sd, device=None):
    return State(sd['W'].to(device), sd['B'].to(device), sd['mu_c'].to(device), sd['mu'].to(device), sd['pi'].to(device),
                 Penalties(**sd['pen']), _load_heads(sd['heads'], device))


def _plain(x, where='checkpoint'):
    """A value a weights-only load accepts (torch.load(weights_only=True)): numpy scalars become Python numbers, numpy
    arrays CPU tensors, containers are converted recursively; anything else is refused at save time (TypeError), never at
    resume."""
    if isinstance(x, np.generic):                       # first: np.float64 subclasses float but pickles as numpy
        return x.item()
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(x).copy())
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {_plain_key(k) if not isinstance(k, str) else k: _plain(v, f'{where}[{k!r}]') for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [_plain(v, f'{where}[{i}]') for i, v in enumerate(x)]
        return out if isinstance(x, list) else tuple(out)
    raise TypeError(f'{where}: {type(x).__name__} cannot be checkpointed (weights-only load); store plain values')


def save_checkpoint(path, state, acc=None, extra=None):
    """Atomic checkpoint (solver 2.0): state (W, B, means, penalties, heads), optional pass accumulators (partial sums and
    completed batch keys), and an optimiser record (pass index, J trace, B-initialisation seed and iterations, tracker).
    Every value is converted to what a weights-only load accepts (_plain), and the written file is loaded back that way
    (memory-mapped) before it replaces the previous checkpoint, so a checkpoint that cannot be resumed is refused here."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    blob = _plain(dict(version=1, state=state_dict(state), acc=None if acc is None else acc.state_dict(), extra=extra))
    with open(tmp, 'wb') as fh:
        torch.save(blob, fh)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        torch.load(tmp, map_location='cpu', weights_only=True, mmap=True)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise TypeError(f'checkpoint {path} would not load with weights_only=True: {e}') from e
    os.replace(tmp, path)
    return path


def load_checkpoint(path, device=None):
    """(state, accumulator state dict or None, extra) from save_checkpoint."""
    blob = torch.load(Path(path), map_location='cpu', weights_only=True)
    return state_from_dict(blob['state'], device), blob['acc'], blob['extra']

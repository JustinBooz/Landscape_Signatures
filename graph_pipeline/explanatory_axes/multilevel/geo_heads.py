"""Matrix-free geographic heads (amendment §1.2, §1.3, §2.3, §2.4): the head normal equation of
    F_geo = C[delta_i L_i(f(s_i))] + lambda_f sum_b ||U_b||^2,   L_i(v) = t_i - 2 h_i^T v + v^T M_i v,   f_i = U^T phi_i,
        sum_i omega_i delta_i phi_i phi_i^T U M_i + lambda_f U = sum_i omega_i delta_i phi_i h_i^T,
solved by conjugate gradients over a cache of the per-row inputs built in one pass at fixed W / B; the bounded
output-rank model U_b = L_b D_b^T; the landmark-doubling check quantities; and the footprint-matched products.

The data weight is exactly omega_i delta_i: no kappa, error, source or cell-count factor (amendment §1.1). Reliability
enters through the known footprint M_i = mean_E A_c^T A_c only; at Q = 0, M_i = I whatever the retained count, and the
equation is the ordinary weighted multioutput ridge. Several heads are concatenated and fitted jointly. The scene
coefficients theta_i never enter: geography predicts the observed token field (h_i, M_i), not shrunk scores.

Rows of the cache. F_geo and its normal equation depend on a view only through (omega_i delta_i, s_i, h_i, M_i), and
M_i = sum_c (m_ic / n_i) A_c^T A_c is linear in the view's normalised footprint. Views of one capture share their
coordinate, hence phi_i and f_i, so their sums are exact at capture level for every Q: a row r carries a weight g_r, a
coordinate, a cell distribution c_r (64 nonnegative numbers summing to 1) and h_r, with M_r = sum_c c_rc A_c^T A_c. For a
view row c_r = m_i / n_i (from its support bits); for a capture row g_r = sum_i omega_i, c_r = sum_i omega_i m_i / n_i / g_r
and h_r = sum_i omega_i h_i / g_r. Both levels give the same operator, right-hand side and objective (tested).

Features come from geo_local.LocalHead (local Nyström windows, the registered representation) or geo.NystromFeatures (a
global head, allowed under the same numerical checks); both are used in the kernel domain with the whitening applied to
coefficient blocks once per product. Nothing is dense in features x features or D x features on the matrix-free path.

L solves at fixed D ("repair": v2/multilevel_geographic_solver_repair_20261005.md, the equivalent small dense solve of
amendment §1.2). Every L solve of fit_rank and RankProblem.solve_L goes through LSolver: when the logged memory estimate
routes it dense, the reduced system A vec(L) = rhs (all cross-head and cross-window blocks) is assembled at the fixed D
from statistics independent of D and of the ridge (G_0, the 64 cell Grams G_c, C, accumulated once over the actual
feature rows, whitened per row block, and reused across cycles and ridges under an identity binding) and solved by
float64 Cholesky with equilibration and bounded refinement against the streamed operator; otherwise matrix-free CG.
Either way a solve is converged only when the fresh relative residual ||rhs - RankProblem.operator(L)|| / ||rhs|| (rhs
recomputed by RankProblem.rhs at the same D; scaled norms, a zero rhs detected by its largest entry) meets the target
and its objective does not exceed the incumbent's; otherwise it is numerically incomplete, with its diagnostics, and an
output-rank fit ends there before any D step. Statistics and fit states are checkpointed under full identities (solver
code and feature-row code ROW_CODE included); HeadProblem.check (the shared budget session) is called at every row block.

Statistics path (repair round 3, 2026-10-05; an equivalent computation of the same alternation, amendment §2.4 "streamed
sufficient statistics"). When a fit's L solves take the reduced dense route, fit_rank runs its cycles from those exact float64
statistics: cycle 0's L solve is LSolver's (fresh streamed residual at the starting D, rhs gap recorded); every D step is the
unchanged step_D with its D-step statistics regrouped from G_0, G_c and C (RankProblem.d_stats_reduced: no pass over the
rows); the later L solves are the same reduced assembly and equilibrated Cholesky with the statistics rhs, accepted on the
dense-system residual and a finite statistics objective. The stopping rule is unchanged (own cycle cap STATS_CYCLES, budget
checked every cycle, fit state written at least every FIT_CHECKPOINT_S and at an interruption). The final L, refreshed by
LSolver at the final D, must meet the fresh streamed residual, have a streamed objective within OBJ_GAP_TOL of its statistics
objective and not exceed the objective of cycle 0 (nor its starting point); otherwise the fit is numerically incomplete.
CG-routed fits keep the per-cycle streamed solves.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §1.2, §1.3, §2.3, §2.4 (governs); readings R68, R69, R72
of config.READINGS; CONTRACT geo_data_weight, output_rank_start, landmark_doubling_tol; "repair" (above).
"""
from __future__ import annotations
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from . import geo as G
from . import geo_local as GL
from . import model as M
from .hashing import stream

F64 = torch.float64
CELLS = M.CELLS
RANK_START = int(C.CONTRACT['output_rank_start']['value'])
DOUBLING_TOL = float(C.CONTRACT['landmark_doubling_tol']['value'])
if C.CONTRACT['geo_data_weight']['value'] != 'omega_delta':
    raise NotImplementedError('geo_heads implements the data weight omega_i delta_i (amendment §1.1)')
DENSE_LIMIT = 6000                    # unknowns m (H + Q) up to which the dense Kronecker solve is allowed (tiny cases)
SVD_PURPOSE = 'geo-output-rank-svd'   # hashed Gaussian probes of the randomized SVD (seed recorded with every use)
ELEMS = 1 << 25                       # elements per temporary block (memory bound only; 256 MB at float64)
PROJ_BUDGET = 1 << 30                 # bytes of the host cache of D^T h (N x R float64); beyond it D^T h is recomputed per block
GATE_ITEMS = ('shrinkage_vs_geographic_weight', 'local_geographic_representation')
SOLVER_VERSION = 'reduced-L-direct-2'  # repair 2026-10-05: LSolver, reduced statistics, fresh-residual acceptance; 2: the
                                       # statistics-path alternation of dense-routed fits (round 3)
DENSE_BYTES = 1 << 32                 # dense L route when its estimated memory fits (engineering routing, not a rank limit)
REFINE_STEPS = 4                      # refinement steps of a dense solve against the streamed operator (one pass each)
CG_RESTARTS = 2                       # matrix-free restarts from the iterate when CG claims tol but the fresh residual misses
SYM_TOL = 2.0 ** -26                  # relative asymmetry of an assembled reduced matrix refused as an assembly error
DENSE_BLOCKS = 8                      # column blocks of the dense-system checks and norms (temporaries about n^2 / 8)
CHECKPOINT_S = 300.0                  # seconds between checkpoints of partial statistics
L_TOL = 1e-10                         # relative-residual target of every L solve (repair: the 1e-10 target is retained)
STATS_CYCLES = 100000                 # cycle cap of the statistics path: large enough for the 1e-9 rule, not a resource bound
FIT_CHECKPOINT_S = 60.0               # statistics path: seconds between fit-state writes (also at phase changes, interruption)
OBJ_GAP_TOL = 1e-9                    # statistics path: |streamed - statistics objective| / |streamed| of the final L
TRACE_HEAD, TRACE_EVERY, TRACE_TAIL = 200, 100, 200   # statistics-path trace: all of the first 200 cycles, every 100th, the
TRACE_POLICY = 'all of the first 200 cycles, then every 100th, and the last 200'      # last 200 (compact rows)
_CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()       # the code that runs (bound by checkpoints)
# The code that turns coordinates into feature rows (geo_local: windows, pairs, kernel, rows; geo: matern32, SparseRows,
# fmm / ftmm): bound with _CODE_SHA by reduced statistics, fit states and head-fit results (repair round 2026-10-05).
ROW_CODE = dict(geo_local=hashlib.sha256(Path(GL.__file__).read_bytes()).hexdigest(),
                geo=hashlib.sha256(Path(G.__file__).read_bytes()).hexdigest())


# ============================================================================================================ gate
def head_rule(gen):
    """The gate of every head computation (amendment §1, §2; config.PENDING 'shrinkage_vs_geographic_weight' and
    'local_geographic_representation'): the design values once certified, the uncertified design in the smoke behind
    --placeholder-amendments, AmendmentPending otherwise (production refuses until both are certified). CacheBuilder and
    build_cache take the rule (or the generation) and call this before any work; HeadProblem refuses a cache built without
    it, so no head solve, output-rank fit or doubling check runs ungated. Returns the rule record kept in the cache meta."""
    obj = C.require_amendment('shrinkage_vs_geographic_weight', gen)
    rep = C.require_amendment('local_geographic_representation', gen)
    if obj.get('geo_weight') != 'omega_delta' or obj.get('kind') != 'geo_predicts_observed_field':
        raise NotImplementedError(f'objective rule {obj.get("kind")!r} / weight {obj.get("geo_weight")!r}: geo_heads implements '
                                  f'the amended criterion with data weight omega_i delta_i (amendment §1.1)')
    if rep.get('kind') != 'local_nystrom_windows':
        raise NotImplementedError(f'representation {rep.get("kind")!r} is not the registered local_nystrom_windows (§2.2)')
    return dict(objective=obj['kind'], geo_weight=obj['geo_weight'], representation=rep['kind'], generation=str(gen.name),
                placeholder=bool(obj.get('placeholder') or rep.get('placeholder')),
                certified=bool(obj.get('certified') and rep.get('certified')), items=list(GATE_ITEMS))


def _gate(rule=None, gen=None):
    """The rule of a head computation: head_rule(gen) when a generation is given (called first, before anything is
    written), else a rule record from head_rule; refused (ValueError) without either."""
    if gen is not None:
        return head_rule(gen)
    ok = isinstance(rule, dict) and rule.get('geo_weight') == 'omega_delta' \
        and rule.get('representation') == 'local_nystrom_windows' and 'generation' in rule
    if not ok:
        raise ValueError('head computations need the amendment gate: pass gen= (head_rule is called first) or the rule '
                         'record of head_rule(gen) (amendment §1, §2; config.require_amendment)')
    return dict(rule)


# ============================================================================================================ small helpers
def gaussian(purpose, shape):
    """Deterministic standard normals of a shape: Box-Muller on counter-based splitmix64 draws (hashing.stream, R51; the
    construction of moments.gaussian)."""
    n = int(np.prod(shape))
    m = (n + 1) // 2
    u = stream(purpose, np.arange(2 * m, dtype=np.uint64)) >> np.uint64(11)
    u1 = (u[:m].astype(np.float64) + 0.5) * 2.0 ** -53
    u2 = u[m:].astype(np.float64) * 2.0 ** -53
    r = np.sqrt(-2.0 * np.log(u1))
    return np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])[:n].reshape(shape)


def _dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _axpy(a, x, y):
    return [a * xi + yi for xi, yi in zip(x, y)]


def cg_blocks(matvec, rhs, x0=None, tol=1e-10, maxiter=None, precond=None):
    """(Preconditioned) conjugate gradients for an SPD operator on a list of matrices (Frobenius inner product), float64.
    Stops at relative residual ||r|| / ||rhs|| <= tol or at maxiter. Returns (x, info: iterations, rel_residual,
    converged)."""
    x = [torch.zeros_like(r) for r in rhs] if x0 is None else [v.clone() for v in x0]
    r = _axpy(-1.0, matvec(x), rhs) if x0 is not None else [v.clone() for v in rhs]
    z = precond(r) if precond is not None else r
    p = [v.clone() for v in z]
    rz = _dot(r, z)
    b2 = max(float(_dot(rhs, rhs)), 1e-300)
    maxiter = int(maxiter or 10 * sum(v.numel() for v in rhs))
    it = 0
    rr = float(_dot(r, r))
    while it < maxiter and rr > tol * tol * b2:
        Ap = matvec(p)
        alpha = rz / _dot(p, Ap)
        x = _axpy(alpha, p, x)
        r = _axpy(-alpha, Ap, r)
        z = precond(r) if precond is not None else r
        rz_new = _dot(r, z)
        p = _axpy(rz_new / rz, p, z)
        rz = rz_new
        rr = float(_dot(r, r))
        it += 1
    rel = math.sqrt(rr / b2)
    return x, dict(iterations=it, rel_residual=rel, converged=bool(rel <= tol), tol=tol)


# ============================================================================================================ footprints
def cells_of_bits(bits, device=None):
    """(V, 64) cell distributions m_i / n_i of footprints given as usable bits."""
    mask = M.bits_to_mask(bits, device)
    return mask / mask.sum(1, keepdim=True)


class Footprints:
    """The model's field tables for footprint algebra at a fixed B: M f, f^T M f, (M + s Lambda)^-1 v (never forming a
    (H + Q)^2 matrix per row)."""

    def __init__(self, state):
        self.state = state
        self.H, self.Q = state.H, state.Q
        B = state.B
        self.Bcat = B.permute(1, 0, 2).reshape(self.H, CELLS * self.Q)
        self.Kd = torch.einsum('chp,chq->cpq', B, B)
        self._K = None

    def apply(self, cells, f):
        """M_r f_r for rows with cell distributions `cells` (V, 64): [f_a + B(c) f_q ; B(c)^T f_a + C(c) f_q],
        B(c) = sum_c c_c B_c, C(c) = sum_c c_c B_c^T B_c."""
        H, Q = self.H, self.Q
        if Q == 0:
            return f
        V = f.shape[0]
        fa, fq = f[:, :H], f[:, H:]
        top = fa + (cells[:, :, None] * fq[:, None, :]).reshape(V, CELLS * Q) @ self.Bcat.T
        bot = torch.einsum('vc,vcq->vq', cells, (fa @ self.Bcat).view(V, CELLS, Q)) \
            + torch.einsum('vpq,vq->vp', (cells @ self.Kd.reshape(CELLS, Q * Q)).view(V, Q, Q), fq)
        return torch.cat([top, bot], 1)

    def quad(self, cells, f, g=None):
        """f_r^T M_r g_r per row (g = f by default)."""
        return (self.apply(cells, f) * (f if g is None else g)).sum(1)

    def solve(self, bits, v, shrink='kappa'):
        """(M_E + s Lambda)^-1 v by the exact Schur block form (amendment §1.2 with a given right-hand side), for
        footprints given as usable bits; s = 64 / n_E ('kappa') or a number / (V,) array."""
        st = self.state
        H, Q = self.H, self.Q
        pen = st.pen
        mask = M.bits_to_mask(bits, st.device)
        n = mask.sum(1)
        if isinstance(shrink, str) and shrink == 'kappa':
            s = M.KAPPA / n
        else:
            s = torch.as_tensor(shrink, dtype=F64, device=st.device).expand(len(n)).clone()
        d = 1.0 + s * pen.lambda_a
        v = v.to(st.device, F64)
        va, vq = v[:, :H], v[:, H:]
        if Q == 0:
            return va / d[:, None]
        if self._K is None:
            self._K = torch.einsum('chp,dhq->cdpq', st.B, st.B)
        mn = mask / n[:, None]
        mu_u, inv = M.unique_masks(mask)
        CB, Gam = M.mask_mats(mu_u, self._K, self.Kd)
        I = torch.eye(Q, dtype=F64, device=st.device)
        Sm = CB[inv] + (s * pen.lambda_q)[:, None, None] * I - Gam[inv] / d[:, None, None]
        rhs = vq - torch.einsum('vc,vcq->vq', mn, (va @ self.Bcat).view(-1, CELLS, Q)) / d[:, None]
        q = torch.linalg.solve(Sm, rhs[..., None])[..., 0]
        Bq = (mn[:, :, None] * q[:, None, :]).reshape(-1, CELLS * Q) @ self.Bcat.T
        return torch.cat([(va - Bq) / d[:, None], q], 1)


def R_apply(bits, state, f, shrink='kappa'):
    """R_E f = (M_E + kappa_E Lambda)^-1 M_E f, applied by solves (amendment §1.3): the head's prediction of the
    visual-only coefficient of a view with footprint E. It equals the visual solve of the synthetic observations
    y = A_c f on that footprint (h = M_E f), with no target token."""
    fp = Footprints(state)
    f = torch.as_tensor(f).to(state.device, F64)
    return fp.solve(bits, fp.apply(cells_of_bits(bits, state.device), f), shrink)


def view_prediction(bits, state, f, V, m, shrink='kappa'):
    """V^T (R_E f - m): the footprint-matched prediction of a view's visual-only score (amendment §1.3), to be validated
    and calibrated against that view's visual-only score; average over a capture's canonical views before comparing at
    capture level."""
    return (R_apply(bits, state, f, shrink) - m) @ V


def place_score(state, f, V, m):
    """V^T (R_64 f - m) for the same all-64-cell reference footprint at every location (amendment §1.3), with the flag
    `extrapolated`: True when training lacked a cell (pi_c = 0), so the reference footprint extrapolates there.
    Returns (scores (N, K), extrapolated: bool, the unsupported cells)."""
    f = torch.as_tensor(f).to(state.device, F64)
    bits = torch.full((f.shape[0],), -1, dtype=torch.int64, device=state.device)          # all 64 bits set
    missing = (state.pi <= 0).nonzero().flatten()
    return view_prediction(bits, state, f, V, m), bool(len(missing)), missing.tolist()


def fusion(tb, state, f, shrink='kappa', gemm=None):
    """The optional geographically conditioned view coefficient (M_i + kappa_i Lambda)^-1 (h_i + kappa_i Lambda f(s_i))
    (amendment §1.3 item 3): a regularised fusion product, not the primary visual score and never a datum for training a
    head."""
    return M.view_solve(tb, state, shrink, f=f, gemm=gemm)


# ============================================================================================================ features
class _NystromOp:
    """Operator face of a global geo.NystromFeatures head: dense centred kernel rows, whitening on coefficient blocks."""

    def __init__(self, head):
        self.head, self.m = head, int(head.m)

    @property
    def centred(self):
        return bool(self.head.centred)

    def rows(self, coords):
        return self.head.raw(coords)[0]

    def to_beta(self, U):
        return self.head.beta(U)

    def from_rows(self, Gm):
        return torch.linalg.solve_triangular(self.head.R, Gm, upper=False)

    def gram_blocks(self, coords, weight, acc=None):
        r = self.rows(coords)
        g = r.T @ (weight.to(r.device, F64)[:, None] * r)
        return g if acc is None else acc + g

    def precond(self, acc, lam):
        X = torch.linalg.solve_triangular(self.head.R, acc, upper=False)
        Gb = torch.linalg.solve_triangular(self.head.R, X.T, upper=False)
        return torch.linalg.cholesky(0.5 * (Gb + Gb.T) + float(lam) * torch.eye(self.m, dtype=F64, device=Gb.device))

    def precond_apply(self, factors, X):
        return torch.cholesky_solve(X, factors)


class _LocalOp:
    def __init__(self, head):
        self.head, self.m = head, int(head.m)

    @property
    def centred(self):
        return bool(self.head.centred)

    def rows(self, coords):
        return self.head.rows(coords)

    def to_beta(self, U):
        return self.head.to_beta(U)

    def from_rows(self, Gm):
        return self.head.from_rows(Gm)

    def gram_blocks(self, coords, weight, acc=None):
        return self.head.gram_blocks(coords, weight, acc)

    def precond(self, acc, lam):
        return self.head.precond(acc, lam)

    def precond_apply(self, factors, X):
        return self.head.precond_apply(factors, X)


def op_of(head):
    if isinstance(head, GL.LocalHead):
        return _LocalOp(head)
    if isinstance(head, G.NystromFeatures):
        return _NystromOp(head)
    raise TypeError(f'no operator face for a head of type {type(head).__name__}')


class Features:
    """Concatenated features of several heads (amendment §1.2: "With several heads concatenate features and U; do not fit
    overlapping heads independently and add their predictions without a joint refit"). Coefficients are lists with one
    block per head."""

    def __init__(self, heads):
        self.heads = list(heads)
        self.ops = [op_of(h) for h in self.heads]
        bad = [b for b, o in enumerate(self.ops) if not o.centred]
        if bad:
            raise ValueError(f'geographic heads {bad} are not centred on the training stream (amendment §2.2)')
        self.sizes = [o.m for o in self.ops]
        self.m = sum(self.sizes)

    @property
    def device(self):
        return self.heads[0].device

    def rows(self, coords):
        return [o.rows(coords) for o in self.ops]

    def to_beta(self, Us):
        return [o.to_beta(U) for o, U in zip(self.ops, Us)]

    def from_rows(self, Gs):
        return [o.from_rows(g) for o, g in zip(self.ops, Gs)]

    def mm(self, rows, betas):
        out = 0.0
        for r, b in zip(rows, betas):
            out = out + G.fmm(r, b)
        return out

    def tmm(self, rows, Y):
        return [G.ftmm(r, Y) for r in rows]

    def zeros(self, width):
        return [torch.zeros(m, int(width), dtype=F64, device=self.device) for m in self.sizes]


# ============================================================================================================ cache
class HeadCache:
    """Per-row inputs of the head fits at a fixed W / B (amendment §2.4: "fit and screen geographic heads on the full
    capture-track fit population using cached h_i, support bits and streamed sufficient statistics. Reuse these caches for
    all lengths/ranks at that W/B; regenerate only when W/B changes"). Arrays (numpy; h may be a memmap on the cold store):
      weight (N,) float64 view / capture mass; delta (N,) bool; coords (N, 2); d1 (N,) = mean_E ||x - mu_c||^2;
      h (N, H+Q) float32 or float64 (never float16); level 'view': bits (N,) uint64, rows (global_index), capture;
      level 'capture': cells (N, 64) float64, capture, n_views.
    Bytes: nbytes(). Built by CacheBuilder (one pass) or to_capture() (reduction of a view-level cache, no tokens)."""

    def __init__(self, level, arrays, meta=None):
        self.level, self.a, self.meta = level, arrays, dict(meta or {})
        self.N = int(len(arrays['weight']))
        self.K = int(arrays['h'].shape[1])

    @staticmethod
    def nbytes(n_rows, K, dtype=np.float32, level='capture'):
        """Bytes of a cache: h (n_rows x K) plus the small per-row arrays."""
        side = 8 + 1 + 16 + 8 + 8 + (8 + 8 if level == 'view' else 64 * 8 + 4)
        return int(n_rows) * (int(K) * np.dtype(dtype).itemsize + side)

    @property
    def mass(self):
        return float(self.a['weight'].sum())

    @property
    def known_mass(self):
        return float(self.a['weight'][self.a['delta']].sum())

    def cells(self, sl, device):
        if self.level == 'view':
            return cells_of_bits(np.ascontiguousarray(self.a['bits'][sl]), device)
        return torch.as_tensor(np.ascontiguousarray(self.a['cells'][sl]), dtype=F64, device=device)

    def chunk(self, sl, device, need_h=True):
        """One block of rows on a device: g = weight * delta (the geographic data weight), cells, h (float64), d1, coords."""
        a = self.a
        t = lambda x, dt=F64: torch.as_tensor(np.ascontiguousarray(x)).to(device, dt)
        w = t(a['weight'][sl])
        delta = t(a['delta'][sl], torch.bool)
        out = dict(g=w * delta.to(F64), weight=w, delta=delta, coords=t(a['coords'][sl]), cells=self.cells(sl, device),
                   d1=t(a['d1'][sl]))
        if need_h:
            out['h'] = t(a['h'][sl])
        return out

    def to_capture(self, dtype=None, path=None):
        """The exact capture-level reduction of a view-level cache: rows = captures (ascending id), g = sum omega_i,
        cells = sum omega_i m_i / n_i / g, h = sum omega_i h_i / g, d1 likewise (float64 sums). Views of a capture must
        share their coordinate (refused otherwise)."""
        if self.level != 'view':
            raise ValueError('to_capture reduces a view-level cache')
        a = self.a
        cap, inv = np.unique(a['capture'], return_inverse=True)
        Cn = len(cap)
        w = a['weight'].astype(np.float64)
        g = np.bincount(inv, weights=w, minlength=Cn)
        first = np.full(Cn, self.N, np.int64)
        np.minimum.at(first, inv, np.arange(self.N))
        co = a['coords'][first]
        same = (a['coords'] == co[inv]) | (np.isnan(a['coords']) & np.isnan(co[inv]))
        if not bool(same.all()):
            raise ValueError('views of one capture carry different coordinates: the capture-level cache is not exact')
        dt = np.dtype(dtype or a['h'].dtype)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError('the head cache stores float32 or float64 (never float16 for training statistics)')
        h = np.lib.format.open_memmap(path, mode='w+', dtype=dt, shape=(Cn, self.K)) if path else np.zeros((Cn, self.K), dt)
        cells = np.zeros((Cn, CELLS))
        d1 = np.bincount(inv, weights=w * a['d1'], minlength=Cn) / g
        step = max(1, ELEMS // max(1, self.K))
        order = np.argsort(inv, kind='stable')
        bounds = np.searchsorted(inv[order], np.arange(Cn + 1))
        for c0 in range(0, Cn, step):
            c1 = min(Cn, c0 + step)
            rows = order[bounds[c0]:bounds[c1]]
            loc = inv[rows] - c0
            acc = np.zeros((c1 - c0, self.K))
            np.add.at(acc, loc, w[rows, None] * np.asarray(a['h'][np.sort(rows)], np.float64)[np.argsort(np.argsort(rows))])
            h[c0:c1] = (acc / g[c0:c1, None]).astype(dt)
            m = M.bits_to_mask(np.ascontiguousarray(a['bits'][rows])).numpy()
            np.add.at(cells[c0:c1], loc, (w[rows] / m.sum(1))[:, None] * m)
        cells /= g[:, None]
        arrays = dict(weight=g, delta=a['delta'][first], coords=co, d1=d1, h=h, cells=cells, capture=cap,
                      n_views=np.bincount(inv, minlength=Cn).astype(np.int32))
        return HeadCache('capture', arrays, dict(self.meta, level='capture', reduced_from='view', dtype=str(dt)))


class CacheBuilder:
    """One pass at a fixed (W, B) over a fitting population -> HeadCache. Rows are appended batch by batch from the
    engine's per-view inputs (model.G_inputs: h_i, d1_i, support bits; or a joint pass's solve record through add_rows).
    level 'view': rows in batch order (with `path` and `n_rows`, h is a float32 / float64 .npy memmap written
    sequentially; the completed batch keys and row count are the resume record, state_dict / load_state_dict).
    level 'capture': exact capture-level sums accumulated directly (capture_ids = the population's capture ids; float64
    per-batch sums added into the store, so a float32 store rounds a capture whose views span batches once more per batch:
    storage precision; not resumable mid-pass: an interrupted pass restarts).
    The amendment gate (head_rule) runs first, before any directory or memmap is created: pass gen= or rule=."""

    def __init__(self, state, level='capture', dtype=np.float32, path=None, n_rows=None, capture_ids=None, gemm=None,
                 rule=None, gen=None):
        self.rule = _gate(rule, gen)
        if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError('the head cache stores float32 or float64 (never float16 for training statistics)')
        self.state, self.level, self.dtype, self.gemm = state, level, np.dtype(dtype), gemm
        self.K = state.H + state.Q
        self.path = None if path is None else Path(path)
        self.keys, self.n = [], 0
        if level == 'capture':
            if capture_ids is None:
                raise ValueError('a capture-level cache needs the capture ids of the population')
            self.cap = np.unique(np.asarray(capture_ids, np.int64))
            N = len(self.cap)
            self.arr = dict(weight=np.zeros(N), delta=np.zeros(N, bool), coords=np.full((N, 2), np.nan), d1=np.zeros(N),
                            cells=np.zeros((N, CELLS)), capture=self.cap, n_views=np.zeros(N, np.int32))
            self.seen = np.zeros(N, bool)
        elif level == 'view':
            self.arr = None if n_rows is None else self._alloc(int(n_rows))
            self.parts = []
            N = n_rows
        else:
            raise ValueError(f'unknown cache level {level}')
        if self.path is not None:
            if N is None:
                raise ValueError('a memmapped cache needs n_rows')
            self.path.parent.mkdir(parents=True, exist_ok=True)
            mode = 'r+' if (self.path.exists() and level == 'view') else 'w+'
            self.h = np.lib.format.open_memmap(self.path, mode=mode, dtype=self.dtype, shape=(int(N), self.K))
        else:
            self.h = None if N is None else np.zeros((int(N), self.K), self.dtype)

    def _alloc(self, N):
        return dict(weight=np.zeros(N), delta=np.zeros(N, bool), coords=np.full((N, 2), np.nan), d1=np.zeros(N),
                    bits=np.zeros(N, np.uint64), rows=np.zeros(N, np.int64), capture=np.zeros(N, np.int64))

    def add(self, batch, key=None):
        """Append a host batch (schema.ViewBatch with coords): per-view inputs from model.G_inputs at the builder's state."""
        tb = M.as_torch(batch, self.state.device)
        gi = M.G_inputs(tb, self.state, self.gemm)
        return self.add_rows(batch, gi['h'], gi['d1'], key)

    def add_rows(self, batch, h, d1, key=None):
        """Append the views of a host batch with their h (V, H+Q) and d1 (V,) (tensors on any device)."""
        if getattr(batch, 'coords', None) is None:
            raise ValueError('the head cache needs the coordinates of the views (missing coordinates as non-finite rows)')
        V = int(len(batch.omega))
        h = h.detach().to('cpu', F64).numpy()
        d1 = d1.detach().to('cpu', F64).numpy()
        coords = np.asarray(batch.coords, np.float64)
        om = np.asarray(batch.omega, np.float64)
        bits = np.asarray(batch.bits, np.uint64)
        delta = np.isfinite(coords).all(1)
        if self.level == 'view':
            rec = dict(weight=om, delta=delta, coords=coords, d1=d1, bits=bits, rows=np.asarray(batch.rows, np.int64),
                       capture=np.asarray(batch.capture, np.int64))
            if self.arr is None:
                self.parts.append(dict(rec, h=h.astype(self.dtype)))
            else:
                sl = slice(self.n, self.n + V)
                for k, v in rec.items():
                    self.arr[k][sl] = v
                self.h[sl] = h
        else:
            slot = np.searchsorted(self.cap, np.asarray(batch.capture, np.int64))
            if not np.array_equal(self.cap[np.minimum(slot, len(self.cap) - 1)], np.asarray(batch.capture, np.int64)):
                raise ValueError('a batch holds captures outside the population of the cache')
            a = self.arr
            new = ~self.seen[slot]
            a['coords'][slot[new]] = coords[new]
            a['delta'][slot[new]] = delta[new]
            self.seen[slot] = True
            ref = a['coords'][slot]
            if not bool(((ref == coords) | (np.isnan(ref) & np.isnan(coords))).all()):
                raise ValueError('views of one capture carry different coordinates: the capture-level cache is not exact')
            m = M.bits_to_mask(bits).numpy()
            np.add.at(a['weight'], slot, om)
            np.add.at(a['d1'], slot, om * d1)
            np.add.at(a['cells'], slot, (om / m.sum(1))[:, None] * m)
            np.add.at(a['n_views'], slot, 1)
            us, inv = np.unique(slot, return_inverse=True)
            acc = np.zeros((len(us), self.K))
            np.add.at(acc, inv, om[:, None] * h)
            self.h[us] = (np.asarray(self.h[us], np.float64) + acc).astype(self.dtype)
        self.n += V
        self.keys.append(M._plain_key(key if key is not None else len(self.keys)))
        return self

    def state_dict(self):
        if self.level != 'view' or self.arr is None or self.path is None:
            raise ValueError('only a memmapped view-level cache is resumable')
        self.h.flush()
        return dict(keys=list(self.keys), n=int(self.n), small={k: torch.from_numpy(v[:self.n].copy()) if v.dtype != np.uint64
                                                                else torch.from_numpy(v[:self.n].view(np.int64).copy())
                                                                for k, v in self.arr.items()})

    def load_state_dict(self, sd):
        self.keys, self.n = list(sd['keys']), int(sd['n'])
        for k, v in sd['small'].items():
            x = v.numpy()
            self.arr[k][:self.n] = x.view(np.uint64) if self.arr[k].dtype == np.uint64 else x
        return self

    def finalize(self, meta=None):
        K = self.K
        base = dict(level=self.level, K=K, H=self.state.H, Q=self.state.Q, dtype=str(self.dtype), batches=len(self.keys),
                    views=int(self.n), W_sha256=_tensor_sha(self.state.W), B_sha256=_tensor_sha(self.state.B),
                    lambda_a=float(self.state.pen.lambda_a), lambda_q=float(self.state.pen.lambda_q))
        base.update(meta or {})
        base['rule'] = dict(self.rule)
        if self.level == 'view':
            if self.arr is None:
                arr = {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]} if self.parts else None
                if arr is None:
                    raise ValueError('empty cache')
            else:
                if self.n != len(self.arr['weight']):
                    raise ValueError(f'the cache was sized for {len(self.arr["weight"])} views, {self.n} were added')
                arr = dict(self.arr, h=self.h)
            if self.path is not None:
                self.h.flush()
            return HeadCache('view', arr, base)
        a = self.arr
        if not bool(self.seen.all()):
            raise ValueError(f'{int((~self.seen).sum())} captures of the population were never added')
        g = a['weight']
        step = max(1, ELEMS // max(1, K))                   # sums -> means in row blocks (no full float64 copy)
        for r0 in range(0, len(g), step):
            self.h[r0:r0 + step] = (np.asarray(self.h[r0:r0 + step], np.float64) / g[r0:r0 + step, None]).astype(self.dtype)
        if self.path is not None:
            self.h.flush()
        arr = dict(weight=g, delta=a['delta'], coords=a['coords'], d1=a['d1'] / g, cells=a['cells'] / g[:, None],
                   capture=a['capture'], n_views=a['n_views'], h=self.h)
        return HeadCache('capture', arr, base)


def _tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().to('cpu', F64).numpy()).tobytes()).hexdigest()


def build_cache(batches, state, level='capture', dtype=np.float32, path=None, n_rows=None, capture_ids=None, gemm=None,
                meta=None, rule=None, gen=None):
    """HeadCache of a stream at the state's (W, B): one pass (CacheBuilder.add per batch), after the amendment gate
    (gen= or rule=; head_rule)."""
    b = CacheBuilder(state, level, dtype, path, n_rows, capture_ids, gemm, rule=rule, gen=gen)
    for batch in (batches() if callable(batches) else batches):
        b.add(batch)
    return b.finalize(meta)


CACHE_CODE_OBJECTS = ('head_rule', '_gate', 'cells_of_bits', 'HeadCache', 'CacheBuilder', '_tensor_sha', 'build_cache')
# Whole-module sha256 of earlier geo_heads.py versions -> cache_code() of that version (computed from the module before the
# repair of 2026-10-05). A cache recorded under such a module sha was produced by that cache code; geographic.cache_for
# reuses it only when it equals the running CACHE_CODE (the cache-building code is byte-identical), never by keeping a
# stale module hash.
CACHE_CODE_LEGACY = {'27c316f02157568694930fbd9782f1a540afae146455ebce6df8f8af02dee353':
                     '9c4f97c62ed686427a44ed1393f4551367549d4377355a610e83e30efcde5aa1'}


def cache_code():
    """Identity of the code that produces a head cache: the source of CACHE_CODE_OBJECTS and the constants they use. The
    cache rows do not depend on the solver, so geographic.cache_for binds this rather than the whole module (repair)."""
    g = globals()
    src = {n: inspect.getsource(g[n]) for n in CACHE_CODE_OBJECTS}
    src['constants'] = repr((str(F64), CELLS, ELEMS, GATE_ITEMS))
    return hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()


CACHE_CODE = cache_code()                  # at import: the cache code that runs


# ============================================================================================================ problem
class HeadProblem:
    """The head fits on one cache at a fixed (W, B): operator products, right-hand side and the directly evaluated objective
        E(U) = sum_r g_r (d1_r - 2 h_r^T f_r + f_r^T M_r f_r) + lambda_f sum_b ||U_b||^2 = C[delta g(f)] + lambda_f ||U||^2,
    which equals F_geo up to a constant in U (the projection loss C[delta (d1 - t)]). Row chunks (feature rows, weights,
    cells, h) are kept in memory when they fit in `row_cache_bytes`, else recomputed per product. `check` (the shared
    budget session's check, repair) is called before every row block of every pass, so each solve, verification,
    objective, D step and evaluation stops resumably at a block boundary."""

    def __init__(self, cache, state, heads, chunk=8192, device=None, row_cache_bytes=1 << 30, check=None):
        _gate(cache.meta.get('rule'))                       # the cache was built under the amendment gate (head_rule)
        for k in ('lambda_a', 'lambda_q'):
            if k in cache.meta and float(cache.meta[k]) != float(getattr(state.pen, k)):
                raise ValueError(f'the cache was built at {k} = {cache.meta[k]}, the state has {getattr(state.pen, k)}')
        self.cache, self.state = cache, state
        self.feats = heads if isinstance(heads, Features) else Features(heads)
        self.dev = torch.device(device) if device is not None else state.device
        self.fp = Footprints(state)
        self.K = state.H + state.Q
        if cache.K != self.K:
            raise ValueError(f'the cache holds {cache.K} coordinates, the state {self.K}')
        self.chunk = int(chunk)
        self._rows = {}
        self._budget = int(row_cache_bytes)
        self._used = 0
        self.passes = 0
        self.check = check

    def chunks(self, need_h=False, start=0):
        """Blocks of rows from row `start` (a multiple of chunk): (rows per head, block dict). Counts one pass."""
        self.passes += 1
        for a in range(int(start), self.cache.N, self.chunk):
            if self.check is not None:
                self.check()
            sl = slice(a, min(self.cache.N, a + self.chunk))
            blk = self.cache.chunk(sl, self.dev, need_h)
            if a in self._rows:
                rows = self._rows[a]
            else:
                rows = self.feats.rows(blk['coords'])
                size = sum(_rows_bytes(r) for r in rows)
                if self._used + size <= self._budget:
                    self._rows[a] = rows
                    self._used += size
            yield rows, blk

    def rhs(self):
        """sum_r g_r phi_r h_r^T per head (whitened coordinates): the streamed cross-moment of the features and h."""
        acc = self.feats.zeros(self.K)
        for rows, blk in self.chunks(need_h=True):
            for b, p in enumerate(self.feats.tmm(rows, blk['g'][:, None] * blk['h'])):
                acc[b] += p
        return self.feats.from_rows(acc)

    def operator(self, Us, lam):
        """U -> sum_r g_r phi_r phi_r^T U M_r + lambda U (amendment §1.2), matrix-free."""
        betas = self.feats.to_beta(Us)
        acc = self.feats.zeros(self.K)
        for rows, blk in self.chunks():
            f = self.feats.mm(rows, betas)
            for b, p in enumerate(self.feats.tmm(rows, blk['g'][:, None] * self.fp.apply(blk['cells'], f))):
                acc[b] += p
        return _axpy(float(lam), Us, self.feats.from_rows(acc))

    def predict(self, Us, chunk_fn=None):
        """f_r = U^T phi_r for every row as a host array (small problems), or chunk_fn(blk, f) per block."""
        betas = self.feats.to_beta(Us)
        out = []
        for rows, blk in self.chunks(need_h=chunk_fn is not None):
            f = self.feats.mm(rows, betas)
            if chunk_fn is None:
                out.append(f.cpu())
            else:
                chunk_fn(blk, f)
        return torch.cat(out) if chunk_fn is None else None

    def value(self, Us, lam):
        """The directly evaluated head objective and its parts: G = sum g (d1 - 2 h f + f M f) / sum g (the capture-weighted
        G loss of the known-coordinate mass), D_G = sum g d1 / sum g, E = sum g (...) + lambda ||U||^2."""
        tot = dict(fit=0.0, d1=0.0, g=0.0)

        def add(blk, f):
            tot['fit'] += float((blk['g'] * (-2.0 * (blk['h'] * f).sum(1) + self.fp.quad(blk['cells'], f))).sum())
            tot['d1'] += float((blk['g'] * blk['d1']).sum())
            tot['g'] += float(blk['g'].sum())

        self.predict(Us, add)
        pen = float(sum((U * U).sum() for U in Us))
        return dict(E=tot['d1'] + tot['fit'] + float(lam) * pen, fit=tot['fit'], penalty=pen, mass=tot['g'],
                    G=(tot['d1'] + tot['fit']) / max(tot['g'], 1e-300), D_G=tot['d1'] / max(tot['g'], 1e-300),
                    lambda_f=float(lam))

    def gradient(self, Us, lam):
        """dE/dU = 2 (operator(U) - rhs): 2 sum_r g_r phi_r (M_r f_r - h_r)^T + 2 lambda U (amendment §1.2
        dL/df = 2 (M_i f - h_i))."""
        return [2.0 * (a - r) for a, r in zip(self.operator(Us, lam), self.rhs())]

    def row_losses(self, coef):
        """Per-row G loss d1_r - 2 h_r^T f_r + f_r^T M_r f_r = mean_E ||x - mu_c - W A_c f(s_r)||^2 (W orthonormal; no target
        token enters the prediction) for a list of U blocks or a Heads model, as a host float64 array (N,); rows without a
        coordinate (g = 0 because delta = 0) carry f = 0, i.e. their control value d1. Saved per row, any stratum, block or
        capture aggregation is applied afterwards."""
        fn = _predictor(self, coef)
        out = []
        self.passes += 1
        for a in range(0, self.cache.N, self.chunk):
            if self.check is not None:
                self.check()
            blk = self.cache.chunk(slice(a, min(self.cache.N, a + self.chunk)), self.dev, need_h=True)
            f = fn(blk['coords'])
            out.append((blk['d1'] - 2.0 * (blk['h'] * f).sum(1) + self.fp.quad(blk['cells'], f)).cpu())
        return torch.cat(out).numpy() if out else np.zeros(0)

    def preconditioner(self, lam):
        """Window-block Jacobi preconditioner blockdiag((G_b + lambda I)^-1) (x) I: G_b the within-window (or whole-head, for
        a global head) weighted feature Gram; one pass over the coordinates, no tokens and no h."""
        accs = [None] * len(self.feats.ops)
        for a in range(0, self.cache.N, self.chunk):
            if self.check is not None:
                self.check()
            blk = self.cache.chunk(slice(a, min(self.cache.N, a + self.chunk)), self.dev, need_h=False)
            for b, o in enumerate(self.feats.ops):
                accs[b] = o.gram_blocks(blk['coords'], blk['g'], accs[b])
        facs = [o.precond(acc, lam) for o, acc in zip(self.feats.ops, accs)]
        return lambda Rs: [o.precond_apply(f, r) for o, f, r in zip(self.feats.ops, facs, Rs)]


def _rows_bytes(r):
    if isinstance(r, G.SparseRows):
        return int(r.csr.values().numel()) * 16 + int(r.csr.crow_indices().numel()) * 8
    return int(r.numel()) * 8


# ============================================================================================================ unrestricted
def solve_dense(problem, lam):
    """The unrestricted head by an explicit Kronecker system (tiny cases only; the "equivalent small dense solve" of
    amendment §1.2): [sum_r g_r (phi_r phi_r^T) (x) M_r + lambda I] vec(U) = vec(sum_r g_r phi_r h_r^T). Returns the list
    of U_b."""
    feats, K = problem.feats, problem.K
    m = feats.m
    if m * K > DENSE_LIMIT:
        raise ValueError(f'dense head solve is for tiny cases (m (H+Q) = {m * K} > {DENSE_LIMIT})')
    dev = problem.dev
    A = float(lam) * torch.eye(m * K, dtype=F64, device=dev)
    rhs = torch.zeros(m, K, dtype=F64, device=dev)
    eyeK = torch.eye(K, dtype=F64, device=dev)
    eyem = torch.eye(m, dtype=F64, device=dev)
    offs = np.concatenate([[0], np.cumsum(feats.sizes)])
    for rows, blk in problem.chunks(need_h=True):
        # whitened dense rows: Phi = (from_rows(rows^T I))^T per head
        V = blk['g'].shape[0]
        phi = torch.cat([o.from_rows(G.ftmm(r, torch.eye(V, dtype=F64, device=dev))).T for o, r in zip(feats.ops, rows)], 1)
        Mr = torch.stack([problem.fp.apply(blk['cells'], eyeK[j].expand(V, K)) for j in range(K)], 2)      # (V, K, K)
        A += torch.einsum('v,vi,vj,vkl->ikjl', blk['g'], phi, phi, Mr).reshape(m * K, m * K)
        rhs += phi.T @ (blk['g'][:, None] * blk['h'])
    U = torch.linalg.solve(A, rhs.reshape(-1)).reshape(m, K)
    return [U[offs[b]:offs[b + 1]] for b in range(len(feats.sizes))]


def solve_heads(problem, lam, x0=None, tol=1e-10, maxiter=None, precond=True, rhs=None):
    """The unrestricted heads of all concatenated features, jointly, by matrix-free conjugate gradients on the normal
    operator (amendment §1.2); window-block preconditioned by default. Returns (list of U_b, info with iterations, the
    measured relative residual and the passes over the cache)."""
    p0 = problem.passes
    rhs = problem.rhs() if rhs is None else rhs
    P = problem.preconditioner(lam) if precond else None
    U, info = cg_blocks(lambda X: problem.operator(X, lam), rhs, x0, tol, maxiter, P)
    info.update(passes=problem.passes - p0, preconditioned=bool(precond), features=problem.feats.m, width=problem.K,
                lambda_f=float(lam))
    return U, info


# ============================================================================================================ output rank
class RankProblem:
    """The bounded output-rank model on a HeadProblem (amendment §2.4): U_b = L_b D_b^T with D_b^T D_b = I_r, D_b of size
    (H + Q) x r_b ("an explicit geographic output-rank model, not a truncation of W, atoms, scene axes or eligible
    geographic output directions"); ||U_b||^2 = ||L_b||^2. With g_r = [L_b^T phi_b,r]_b (stacked, R = sum_b r_b) and
    D = [D_1 | ... ]: f_r = D g_r, and E = sum g (d1 - 2 (D^T h)^T g + g^T (D^T M D) g) + lambda ||L||^2."""

    def __init__(self, problem, D):
        self.p = problem
        self.set_D(D)

    def set_D(self, D):
        p = self.p
        self.D = [d.to(p.dev, F64) for d in D]
        self.ranks = [int(d.shape[1]) for d in self.D]
        self.cols = np.concatenate([[0], np.cumsum(self.ranks)])
        Dc = torch.cat(self.D, 1)
        H, Q = p.fp.H, p.fp.Q
        Da, Dq = Dc[:H], Dc[H:]
        self.N0 = Da.T @ Da
        if Q:
            BD = torch.einsum('chq,qr->chr', p.state.B, Dq)                               # B_c D_q (64, H, R)
            X = torch.einsum('hs,chr->csr', Da, BD)                                       # D_a^T B_c D_q
            self.KD = X + X.transpose(1, 2) + torch.einsum('chs,chr->csr', BD, BD)        # (64, R, R)
        else:
            self.KD = None
        self.Dc = Dc
        self._proj = None

    def split(self, X):
        return [X[:, self.cols[b]:self.cols[b + 1]] for b in range(len(self.ranks))]

    def proj(self):
        """D^T h_r for every row (N, R) float64 on the host: one pass over h, reused by every L solve at this D."""
        if self._proj is None:
            out = np.empty((self.p.cache.N, int(self.cols[-1])))
            a = 0
            for rows, blk in self.p.chunks(need_h=True):
                n = blk['h'].shape[0]
                out[a:a + n] = (blk['h'] @ self.Dc).cpu().numpy()
                a += n
            self._proj = out
        return self._proj

    def _Ng(self, cells, g):
        """(D^T M_r D) g_r per row."""
        out = g @ self.N0
        if self.KD is not None:
            R = g.shape[1]
            out = out + torch.einsum('vc,vcr->vr', cells, (g @ self.KD.permute(1, 0, 2).reshape(R, CELLS * R)).view(-1, CELLS, R))
        return out

    def _g(self, rows, betas):
        return torch.cat([G.fmm(r, b) for r, b in zip(rows, betas)], 1)

    def _rows_at(self, a, n):
        return torch.as_tensor(self.proj()[a:a + n], dtype=F64, device=self.p.dev)

    def _cached(self):
        """D^T h of every row is kept on the host when N x R float64 fits PROJ_BUDGET (else recomputed from h per block)."""
        return self.p.cache.N * int(self.cols[-1]) * 8 <= PROJ_BUDGET

    def _hD(self, a, blk):
        return self._rows_at(a, blk['g'].shape[0]) if self._cached() else blk['h'] @ self.Dc

    def rhs(self):
        feats = self.p.feats
        acc = [torch.zeros(m, r, dtype=F64, device=self.p.dev) for m, r in zip(feats.sizes, self.ranks)]
        a = 0
        for rows, blk in self.p.chunks(need_h=not self._cached()):
            n = blk['g'].shape[0]
            Y = self.split(blk['g'][:, None] * self._hD(a, blk))
            for b, (r, y) in enumerate(zip(rows, Y)):
                acc[b] += G.ftmm(r, y)
            a += n
        return feats.from_rows(acc)

    def operator(self, Ls, lam):
        """L -> [sum_r g_r phi_b,r ((D^T M_r D) g_r)_b^T + lambda L_b]_b: the head normal equation with D^T M_i D and D^T h_i,
        every head's contribution inside g_r (amendment §2.4)."""
        feats = self.p.feats
        betas = feats.to_beta(Ls)
        acc = [torch.zeros_like(L) for L in Ls]
        for rows, blk in self.p.chunks():
            Y = self.split(blk['g'][:, None] * self._Ng(blk['cells'], self._g(rows, betas)))
            for b, (r, y) in enumerate(zip(rows, Y)):
                acc[b] += G.ftmm(r, y)
        return _axpy(float(lam), Ls, feats.from_rows(acc))

    def value(self, Ls, lam):
        """E at (L, D), evaluated directly from the rows."""
        betas = self.p.feats.to_beta(Ls)
        fit = d1 = mass = 0.0
        a = 0
        for rows, blk in self.p.chunks(need_h=not self._cached()):
            n = blk['g'].shape[0]
            g = self._g(rows, betas)
            fit += float((blk['g'] * (-2.0 * (self._hD(a, blk) * g).sum(1) + (self._Ng(blk['cells'], g) * g).sum(1))).sum())
            d1 += float((blk['g'] * blk['d1']).sum())
            mass += float(blk['g'].sum())
            a += n
        pen = float(sum((L * L).sum() for L in Ls))
        return dict(E=d1 + fit + float(lam) * pen, fit=fit, penalty=pen, mass=mass, G=(d1 + fit) / max(mass, 1e-300),
                    D_G=d1 / max(mass, 1e-300), lambda_f=float(lam))

    def solve_L(self, lam, x0=None, tol=1e-10, maxiter=None, precond=True, stats_dir=None):
        """The L solve at this D through LSolver (repair): reduced direct solve or matrix-free CG, accepted only on the
        fresh streamed residual and the incumbent objective."""
        p0 = self.p.passes
        L, info = LSolver(self.p, lam, tol, maxiter, precond, stats_dir)(self, x0)
        info.update(passes=self.p.passes - p0, ranks=list(self.ranks), lambda_f=float(lam))
        return L, info

    def d_stats(self, Ls):
        """Statistics of the D step at fixed L (one pass over h): Hs = sum_r g_r h_r g_r^T ((H+Q) x R), GG = sum g g g^T,
        GGc = sum_r g_r c_rc g_r g_r^T (64 x R x R), d1 and the penalty."""
        p = self.p
        betas = p.feats.to_beta(Ls)
        R = int(self.cols[-1])
        Hs = torch.zeros(p.K, R, dtype=F64, device=p.dev)
        GG = torch.zeros(R, R, dtype=F64, device=p.dev)
        GGc = torch.zeros(CELLS, R, R, dtype=F64, device=p.dev) if p.fp.Q else None
        d1 = 0.0
        for rows, blk in p.chunks(need_h=True):
            g = self._g(rows, betas)
            wg = blk['g'][:, None] * g
            Hs += blk['h'].T @ wg
            GG += g.T @ wg
            if GGc is not None:
                GGc += torch.einsum('vc,vr,vs->crs', blk['cells'], wg, g)
            d1 += float((blk['g'] * blk['d1']).sum())
        return dict(Hs=Hs, GG=GG, GGc=GGc, d1=d1, pen=float(sum((L * L).sum() for L in Ls)))

    def d_stats_reduced(self, stats, Ls):
        """The statistics of d_stats from the reduced statistics of LSolver (statistics path, repair round 3), no pass over
        the rows: with Lf the block-diagonal stack of the L_b (m x R; head b's feature rows, its rank columns), g_r = Lf^T
        phi_r (whitened phi), so Hs = sum g h g^T = C^T Lf, GG = sum g g g^T = Lf^T G_0 Lf, GGc_c = sum g c_c g g^T =
        Lf^T G_c Lf, d1 = sum g d1 (the same sums regrouped; mathematically identical to d_stats)."""
        p = self.p
        off = np.concatenate([[0], np.cumsum(p.feats.sizes)]).astype(int)
        G0 = stats['G0']
        Lf = torch.zeros(p.feats.m, int(self.cols[-1]), dtype=F64, device=G0.device)
        for b, L in enumerate(Ls):
            Lf[off[b]:off[b + 1], int(self.cols[b]):int(self.cols[b + 1])] = L.to(G0.device, F64)
        GGc = Lf.T @ stats['Gc'] @ Lf if p.fp.Q else None
        return dict(Hs=stats['C'].T @ Lf, GG=Lf.T @ G0 @ Lf, GGc=GGc, d1=float(stats['sd1']),
                    pen=float(sum((L * L).sum() for L in Ls)))

    def _MD(self, st, Dc):
        """sum_r g_r M_r D g_r g_r^T = [D_a GG + sum_c B_c D_q GGc ; sum_c B_c^T D_a GGc + sum_c B_c^T B_c D_q GGc]."""
        H, Q = self.p.fp.H, self.p.fp.Q
        Da, Dq = Dc[:H], Dc[H:]
        top = Da @ st['GG']
        if not Q:
            return top
        B = self.p.state.B
        DqG = torch.einsum('qr,crs->cqs', Dq, st['GGc'])                                 # D_q GGc_c (64, Q, R)
        top = top + torch.einsum('chq,cqs->hs', B, DqG)
        bot = torch.einsum('chq,hr,crs->qs', B, Da, st['GGc']) + torch.einsum('cpq,cqs->ps', self.p.fp.Kd, DqG)
        return torch.cat([top, bot], 0)

    def d_value(self, st, Dc, lam):
        """E as a function of D at fixed L, from the D-step statistics (exact)."""
        return st['d1'] - 2.0 * float((Dc * st['Hs']).sum()) + float((Dc * self._MD(st, Dc)).sum()) + float(lam) * st['pen']

    def d_gradient(self, st, Dc):
        """dE/dD = 2 sum_r g_r (M_r f_r - h_r) g_r^T (amendment §2.4), every column block the gradient of its head's D_b."""
        return 2.0 * (self._MD(st, Dc) - st['Hs'])

    def step_D(self, Ls, lam, iters=20, rel_stop=1e-12, stats=None):
        """D update on its Stiefel constraint at fixed L (amendment §2.4): majorise-minimise with the Lipschitz bound ell of
        D -> sum g M D g g^T (power iteration), D_b+ = polar(ell D_b - (gradient / 2)_b) for every head, accepted only if the
        directly evaluated E does not rise (ell doubled on a rejection). Returns (accepted iterations, E before, E after).
        With `stats` (LSolver's reduced statistics; statistics path) its D-step statistics are d_stats_reduced (the same
        sums, no pass over the rows); the update is unchanged."""
        st = self.d_stats(Ls) if stats is None else self.d_stats_reduced(stats, Ls)
        Dc = self.Dc
        x = torch.as_tensor(gaussian(SVD_PURPOSE + '|lipschitz', tuple(Dc.shape)), dtype=F64, device=Dc.device)
        ell = 0.0
        for _ in range(30):
            y = self._MD(st, x)
            ell = float(y.norm() / x.norm().clamp(min=1e-300))
            x = y / y.norm().clamp(min=1e-300)
        ell = 1.01 * ell + 1e-300
        e0 = e_cur = self.d_value(st, Dc, lam)
        acc = 0
        for _ in range(int(iters)):
            Gm = ell * Dc - (self._MD(st, Dc) - st['Hs'])
            cand = torch.cat([M.polar(Gm[:, self.cols[b]:self.cols[b + 1]])[0] for b in range(len(self.ranks))], 1)
            e_new = self.d_value(st, cand, lam)
            if not (math.isfinite(e_new) and e_new <= e_cur):
                ell *= 2.0
                if ell > 1e12 * (1.0 + abs(e_cur)):
                    break
                continue
            gain = e_cur - e_new
            Dc, e_cur, acc = cand, e_new, acc + 1
            if gain <= rel_stop * abs(e_cur):
                break
        if acc:
            self.set_D(self.split(Dc))
        return acc, e0, e_cur


def init_D(problem, b, r, exclude=None, oversample=8, power=1, purpose=SVD_PURPOSE, probes=8):
    """Output directions of head b from the streamed cross-moment C_b = sum_r g_r phi_b,r h_r^T (m_b x (H+Q)) (amendment
    §2.4): its leading r right singular vectors by a matrix-free randomized SVD (hashed Gaussian probes with the recorded
    purpose; `power` subspace iterations; each product one pass over the cache), outside `exclude` (an incumbent D, whose
    span is projected out: "grow using its residual outside the incumbent D"). The residual error is estimated with fresh
    probes: ||C^T w - D D^T C^T w||^2 / ||C^T w||^2 over `probes` Gaussian w (after the projection). Returns (D (H+Q, r),
    info)."""
    feats, K, dev = problem.feats, problem.K, problem.dev
    op = feats.ops[b]
    k = min(K - (0 if exclude is None else exclude.shape[1]), int(r) + int(oversample))
    r = min(int(r), k)
    out = (lambda Y: Y) if exclude is None else (lambda Y: Y - exclude @ (exclude.T @ Y))

    def Ct(Om):                                         # C_b^T Om = sum_r g_r h_r (phi_b,r^T Om)^T   (K, k)
        beta = op.to_beta(Om)
        Y = torch.zeros(K, Om.shape[1], dtype=F64, device=dev)
        for rows, blk in problem.chunks(need_h=True):
            Y += blk['h'].T @ (blk['g'][:, None] * G.fmm(rows[b], beta))
        return out(Y)

    def Cm(Qm):                                         # C_b Q = sum_r g_r phi_b,r (Q^T h_r)^T      (m_b, k)
        Qm = out(Qm)
        acc = torch.zeros(op.m, Qm.shape[1], dtype=F64, device=dev)
        for rows, blk in problem.chunks(need_h=True):
            acc += G.ftmm(rows[b], blk['g'][:, None] * (blk['h'] @ Qm))
        return op.from_rows(acc)

    tag = f'{purpose}|head={b}|m={op.m}|k={k}|excl={0 if exclude is None else exclude.shape[1]}'
    Om = torch.as_tensor(gaussian(tag, (op.m, k)), dtype=F64, device=dev)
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
    probe = torch.as_tensor(gaussian(tag + '|residual', (op.m, int(probes))), dtype=F64, device=dev)
    Yp = Ct(probe)
    res = float(((Yp - D @ (D.T @ Yp)) ** 2).sum() / (Yp ** 2).sum().clamp(min=1e-300))
    return D, dict(head=b, rank=r, purpose=tag, oversample=int(oversample), power=int(power), singular_values=sv.tolist(),
                   residual=res, probes=int(probes), excluded=0 if exclude is None else int(exclude.shape[1]))


def rank_schedule(K, start=RANK_START):
    """Output ranks of amendment §2.4: r = min(8, H+Q), then 16, 32, ... up to H+Q."""
    r = min(int(start), int(K))
    out = [r]
    while out[-1] < K:
        out.append(min(2 * out[-1], int(K)))
    return out


# ============================================================================================================ reduced L (repair)
def _check(problem):
    fn = getattr(problem, 'check', None)
    if fn is not None:
        fn()


def _log(msg):
    from .store import log
    log('geography', msg)


def _digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str, separators=(',', ':')).encode()).hexdigest()


def _amax(xs):
    """Largest absolute entry of a tensor or a list of tensors: 0.0 only when every entry is exactly zero (no squares, so
    nothing underflows), nan / inf when an entry is."""
    vals = [float(x.abs().max()) for x in (xs if isinstance(xs, (list, tuple)) else [xs]) if x.numel()]
    if any(not math.isfinite(v) for v in vals):
        return float('nan') if any(math.isnan(v) for v in vals) else float('inf')
    return max(vals, default=0.0)


def _nrm(xs):
    """Euclidean (Frobenius) norm of a tensor or a list of tensors, scaled by the largest entry so that tiny or huge entries
    neither underflow nor overflow in the squares (exact zero only for an exactly zero argument)."""
    xs = list(xs) if isinstance(xs, (list, tuple)) else [xs]
    s = _amax(xs)
    if s == 0.0 or not math.isfinite(s):
        return s
    return s * math.sqrt(sum(float(((x / s) ** 2).sum()) for x in xs))


def _rel(rn, bn):
    """Relative residual rn / bn (norms from _nrm): nan when either is not finite (never certifiable); for an exactly zero
    reference 0 when the residual is exactly zero too, else inf."""
    if not (math.isfinite(rn) and math.isfinite(bn)):
        return float('nan')
    return rn / bn if bn > 0 else (0.0 if rn == 0.0 else float('inf'))


def _save(obj, path):
    """Atomic torch.save (temporary file, fsync, replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def tensors_sha(*ts):
    """sha256 of tensors / arrays in order (dtype, shape, bytes; None allowed)."""
    h = hashlib.sha256()
    for t in ts:
        if t is None:
            h.update(b'none')
            continue
        a = np.ascontiguousarray(t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t))
        h.update(f'{a.dtype.str}{a.shape}'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def feature_identity(head):
    """Exact identity of a head's features: settings, window keys, landmarks, whitening factors and centring vector
    (memoised on the centred head, which is immutable)."""
    local = isinstance(head, GL.LocalHead)
    anchor = head.center_raw if local else head.kbar
    memo = getattr(head, '_exact_identity', None)
    if memo is not None and memo[0] is anchor:
        return memo[1]
    if local:
        facs = [x for k in sorted(head.buckets) for x in head.buckets[k]]
        rec = dict(kind=head.kind, length=head.length, factor=head.factor, origin=list(head.origin), jitter=head.jitter,
                   m=int(head.m), centring=head.centring_record(),
                   sha256=tensors_sha(head.keys, head.off, head.Z, anchor, *facs))
    else:
        rec = dict(kind=head.kind, length=float(head.length), jitter=float(head.jitter), m=int(head.m),
                   centring=head.centring_record(), sha256=tensors_sha(head.Z, head.R, anchor))
    head._exact_identity = (anchor, rec)
    return rec


def cache_identity(cache):
    """The recorded identity of a head cache (geographic.cache_for), else a fingerprint of all its arrays (tests,
    reductions), with its level and shape."""
    base = dict(level=cache.level, N=int(cache.N), K=int(cache.K))
    if cache.meta.get('identity') is not None:
        return dict(base, recorded=cache.meta['identity'])
    h = hashlib.sha256()
    for k in sorted(cache.a):
        a = cache.a[k]
        h.update(f'{k}{a.dtype.str}{tuple(a.shape)}'.encode())
        step = max(1, ELEMS // max(1, int(np.prod(a.shape[1:]))))
        for r0 in range(0, len(a), step):
            h.update(np.ascontiguousarray(a[r0:r0 + step]).tobytes())
    return dict(base, content=h.hexdigest())


def stats_identity(problem):
    """What the reduced statistics depend on: the cache, the exact features in order, the chunking (summation order and
    resume boundaries), float64, the solver code and the feature-row code (ROW_CODE); never D, the ridge or the ranks."""
    return dict(kind='reduced-L-statistics', version=SOLVER_VERSION, code=_CODE_SHA, row_code=dict(ROW_CODE),
                cache=cache_identity(problem.cache), features=[feature_identity(h) for h in problem.feats.heads],
                K=int(problem.K), Q=int(problem.fp.Q), chunk=int(problem.chunk), dtype='float64')


def _rows_dense(r):
    """Centred, unwhitened feature rows of one head as a dense (V, m_b) block, from the CSR rows (no V x V identity)."""
    if isinstance(r, G.SparseRows):
        return r.csr.to_dense() - r.known.to(F64)[:, None] * r.center[None, :]
    return r


def _whiten_rows(feats, X):
    """blockdiag_b(R_b^-1) X for X (m, n) in feature order (each head's from_rows on its row block)."""
    out, o = [], 0
    for op, mb in zip(feats.ops, feats.sizes):
        out.append(op.from_rows(X[o:o + mb]))
        o += mb
    return torch.cat(out, 0)


def _cell_grams(Kc, wc):
    """sum_r wc_rc k_r k_r^T for every cell c (64, m, m), in cell groups whose temporary is bounded by ELEMS."""
    V, m = Kc.shape
    out = torch.empty(CELLS, m, m, dtype=F64, device=Kc.device)
    step = max(1, ELEMS // max(1, V * m))
    for c0 in range(0, CELLS, step):
        c1 = min(CELLS, c0 + step)
        out[c0:c1] = ((wc[:, c0:c1, None] * Kc[:, None, :]).reshape(V, (c1 - c0) * m).T @ Kc).view(c1 - c0, m, m)
    return out


def reduced_stats(problem, path=None, every_s=CHECKPOINT_S):
    """Statistics of the reduced L system, independent of D and of the ridge (repair "Exact system and reusable sufficient
    statistics"): one fused pass over the actual centred feature rows of the concatenated heads accumulates, in float64,
    G_0 = sum g phi phi^T, G_c = sum g c_c phi phi^T (64 cells; Q > 0 only), C = sum g phi h^T, sum g d1 and sum g, in
    whitened phi: every block of kernel rows is whitened (the operator's from_rows) before it is accumulated. That equals
    whitening the kernel-domain sums once at the end, but does not amplify their rounding by cond(R) (repair round
    2026-10-05: an ill-conditioned global head, cond(R) about 1.5e3, agreed with the streamed operator to 2e-13 whitened
    at the end and 7e-15 per row block). With `path` (a directory) complete statistics of the same identity are reused,
    partial sums resume at their completed row range (bitwise equal with the same chunking), and partial sums are
    checkpointed every `every_s` seconds and at a budget interruption (after whole blocks only).
    Returns dict(G0, Gc, C, sd1, sw, meta)."""
    feats, K, dev, Q = problem.feats, problem.K, problem.dev, problem.fp.Q
    ident = stats_identity(problem)
    key = _digest(ident)
    d = None if path is None else Path(path) / key[:24]
    if d is not None and (d / 'stats.pt').exists():
        z = torch.load(d / 'stats.pt', map_location='cpu', weights_only=True)
        if z.get('key') == key:
            return dict({k: None if z[k] is None else z[k].to(dev) for k in ('G0', 'Gc', 'C')}, sd1=float(z['sd1']),
                        sw=float(z['sw']), meta=dict(z['meta'], reused=True))
    m = feats.m
    zeros = lambda *s: torch.zeros(*s, dtype=F64, device=dev)
    acc = dict(G0=zeros(m, m), Gc=zeros(CELLS, m, m) if Q else None, C=zeros(m, K), sd1=zeros(()), sw=zeros(()))
    start, prior = 0, 0.0
    if d is not None and (d / 'partial.pt').exists():
        z = torch.load(d / 'partial.pt', map_location='cpu', weights_only=True)
        if z.get('key') == key:
            acc = {k: None if z[k] is None else z[k].to(dev) for k in acc}
            start, prior = int(z['rows']), float(z['seconds'])
    t0 = last = time.time()
    done = start

    def save_partial():
        _save(M._plain(dict(acc, key=key, identity=ident, rows=done, seconds=prior + time.time() - t0)), d / 'partial.pt')

    try:
        for rows, blk in problem.chunks(need_h=True, start=start):
            P = _whiten_rows(feats, torch.cat([_rows_dense(r) for r in rows], 1).T).T      # whitened rows phi_r (V, m)
            w = blk['g']
            wP = w[:, None] * P
            dG0, dC = P.T @ wP, wP.T @ blk['h']
            dGc = _cell_grams(P, w[:, None] * blk['cells']) if Q else None
            acc['G0'] += dG0
            acc['C'] += dC
            if Q:
                acc['Gc'] += dGc
            acc['sd1'] += (w * blk['d1']).sum()
            acc['sw'] += w.sum()
            done += int(P.shape[0])
            if d is not None and time.time() - last >= every_s:
                save_partial()
                last = time.time()
    except Exception as error:
        from .resources import BudgetInterrupted
        if d is not None and isinstance(error, BudgetInterrupted):
            save_partial()
            error.checkpoint = str(d / 'partial.pt')
        raise
    out = dict(G0=acc['G0'], Gc=acc['Gc'] if Q else None, C=acc['C'], sd1=float(acc['sd1']), sw=float(acc['sw']))
    out['meta'] = dict(key=key, rows=int(done), resumed_from=int(start), seconds=prior + time.time() - t0, reused=False,
                       features=int(m), cell_grams=bool(Q), device=str(dev), whitening='per row block')
    if d is not None:
        from .store import atomic_json
        _save(M._plain(dict(out, key=key, identity=ident)), d / 'stats.pt')
        atomic_json(d / 'manifest.json', dict(identity=ident, key=key, meta=out['meta']))
    return out


def dense_plan(problem, ranks):
    """The logged estimate that routes an L solve (repair: an engineering decision, not a maximum rank or feature count).
    Memory in float64 elements, n = sum_b m_b r_b unknowns: the solve, budgeted at 6 n^2 (measured peak of
    _dense_solve with the caller's matrix, 2026-10-05: 4.1 n^2 on the RTX 5090 and about 4.3 n^2 on the CPU: the
    caller's matrix, the symmetric and equilibrated copies and the factor; the implementation before this round,
    with whole-matrix temporaries in its checks and norms, peaked at 7.25 n^2 on the 5090 and 5.1 n^2 on the CPU);
    the per-block temporaries of reduced_system (three (m_b r_b) x (m_e r_e) blocks of the largest head and, at
    Q > 0, its copied cell-Gram and KD slices); the statistics (G_0, the 64 G_c at Q > 0 and C, resident, plus one
    block's increments of the Grams); and the row-block temporaries of the statistics pass (kernel rows, whitened
    and weighted rows, h, the bounded cell-Gram block). The terms are summed although they are not all live at
    once (conservative). Work: that pass, the assembly and the factorization. Dense when the memory fits
    DENSE_BYTES, else the matrix-free path."""
    sizes = [int(mb) for mb in problem.feats.sizes]
    m, K, V, Q, N = problem.feats.m, problem.K, problem.chunk, problem.fp.Q, problem.cache.N
    nsz = [mb * int(r) for mb, r in zip(sizes, ranks)]
    n = int(sum(nsz))
    nc = CELLS if Q else 0
    nmax, mmax, rmax = max(nsz, default=0), max(sizes, default=0), max((int(r) for r in ranks), default=0)
    parts = dict(solve=6 * n * n, assembly=3 * nmax * nmax + nc * (mmax * mmax + rmax * rmax),
                 statistics=2 * (1 + nc) * m * m + m * K, row_blocks=V * (4 * m + K) + min(ELEMS, V * nc * m))
    nbytes = 8 * int(sum(parts.values()))
    flops = 2.0 * N * m * ((1 + nc) * m + K) + 2.0 * (1 + nc) * n * n + n ** 3 / 3.0
    return dict(route='dense' if nbytes <= DENSE_BYTES else 'cg', unknowns=n, features=int(m), rows=int(N), bytes=nbytes,
                limit_bytes=DENSE_BYTES, flops=flops, bytes_by_part={k: 8 * int(v) for k, v in parts.items()})


def reduced_system(stats, rp, lam):
    """The reduced system at the fixed D of rp: A = [G_0 (x) N_0 + sum_c G_c (x) KD_c]_(b,e) + lambda_f I, L flattened by
    (head b, feature j, rank coordinate a) -> noff_b + j r_b + a, every cross-head and cross-window block included (N_0
    and KD of RankProblem.set_D: D^T M_r D = N_0 + sum_c c_rc KD_c exactly as the streamed operator applies it), and
    rhs = [vec(C_b D_b)]_b. Returns (A, rhs)."""
    sizes, ranks, cols = rp.p.feats.sizes, rp.ranks, rp.cols
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    nsz = [mb * rb for mb, rb in zip(sizes, ranks)]
    noff = np.concatenate([[0], np.cumsum(nsz)]).astype(int)
    G0, Gc = stats['G0'], stats['Gc']
    A = torch.empty(int(noff[-1]), int(noff[-1]), dtype=F64, device=G0.device)
    for b in range(len(sizes)):
        for e in range(len(sizes)):
            sb, se = slice(off[b], off[b + 1]), slice(off[e], off[e + 1])
            cb, ce = slice(int(cols[b]), int(cols[b + 1])), slice(int(cols[e]), int(cols[e + 1]))
            blk = torch.einsum('jk,ad->jakd', G0[sb, se], rp.N0[cb, ce])
            if rp.KD is not None:
                mb, me, rb, re = sizes[b], sizes[e], ranks[b], ranks[e]
                kd = Gc[:, sb, se].reshape(CELLS, mb * me).T @ rp.KD[:, cb, ce].reshape(CELLS, rb * re)
                blk = blk + kd.view(mb, me, rb, re).permute(0, 2, 1, 3)
            A[noff[b]:noff[b + 1], noff[e]:noff[e + 1]] = blk.reshape(nsz[b], nsz[e])
    A.diagonal().add_(float(lam))
    rhs = torch.cat([(stats['C'][off[b]:off[b + 1]] @ rp.D[b]).reshape(-1) for b in range(len(sizes))])
    return A, rhs


def _flat(Ls):
    return torch.cat([L.reshape(-1) for L in Ls])


def _unflat(x, sizes, ranks):
    out, a = [], 0
    for mb, rb in zip(sizes, ranks):
        out.append(x[a:a + mb * rb].reshape(mb, rb).clone())
        a += mb * rb
    return out


def _blocks_of(n):
    """Column ranges of a dense n x n system in DENSE_BLOCKS blocks (checks and norms hold about n^2 / DENSE_BLOCKS)."""
    step = max(1, -(-int(n) // DENSE_BLOCKS))
    return [(a, min(int(n), a + step)) for a in range(0, int(n), step)]


def _norm1(X):
    """||X||_1, the largest absolute column sum, in column blocks (no n^2 temporary; on CUDA a whole-matrix
    X.abs().sum(0) peaked at about 3 n^2 of temporaries, measured 2026-10-05)."""
    return max((float(X[:, a:c].abs().sum(0).max()) for a, c in _blocks_of(X.shape[1])), default=0.0)


def _cond1(solve, norm1, n, device):
    """1-norm condition estimate ||A||_1 ||A^-1||_1 of a symmetric positive definite A from solves with its factor and
    its 1-norm (Hager / Higham, as LAPACK xPOCON; a lower bound of the condition number)."""
    n = int(n)
    x = torch.full((n, 1), 1.0 / n, dtype=F64, device=device)
    est = 0.0
    for _ in range(5):
        y = solve(x)
        e = float(y.abs().sum())
        if e <= est:
            break
        est = e
        sg = torch.sign(y)
        sg[sg == 0] = 1.0
        z = solve(sg)
        if float(z.abs().max()) <= float((z * x).sum()):
            break
        x = torch.zeros_like(x)
        x[int(z.abs().argmax())] = 1.0
    i = torch.arange(n, dtype=F64, device=device)
    alt = ((1.0 - 2.0 * (i % 2)) * (1.0 + i / max(n - 1, 1)))[:, None]
    est = max(est, 2.0 * float(solve(alt).abs().sum()) / (3.0 * n))
    return float(norm1) * est


def _dense_solve(A, b):
    """Float64 Cholesky of the reduced system after finite and symmetry checks, with diagonal equilibration and two
    refinement steps on the dense system (repair "Accuracy and failure behavior" 1; LAPACK xPOSVX): no jitter, ridge
    change, eigenvalue clipping or pseudoinverse. Diagnostics carry two 1-norm condition estimates (Hager / Higham, as
    LAPACK xPOCON): condition_estimate_equilibrated of the factored S A S (S = diag(A)^-1/2) and condition_estimate_A of
    A itself (from the same factor: A^-1 = S (S A S)^-1 S). Memory (round 2): finiteness and scale are reductions, the
    asymmetry and the 1-norms are taken in column blocks, the symmetric and equilibrated copies are single allocations
    (the same arithmetic as before) and S A S is freed once factored, so besides the caller's matrix it holds at most the
    symmetric A, S A S and the factor, then A, the factor and a solve's working copy (dense_plan budgets 6 n^2). Returns
    (x or None, diagnostics, solve, the symmetric A)."""
    n = int(A.shape[0])
    finite = all(X.numel() == 0 or (math.isfinite(float(X.max())) and math.isfinite(float(X.min()))) for X in (A, b))
    if finite:                                              # max / min propagate nan, so this is the full finite check
        scale = max(abs(float(A.max())), abs(float(A.min())), 1e-300) if A.numel() else 1e-300
        sym = max((float((A[a:c] - A[:, a:c].T).abs().max()) for a, c in _blocks_of(n)), default=0.0) / scale
    else:
        sym = float('nan')
    diag = dict(unknowns=n, finite=finite, symmetry_error=sym, equilibrated=True)
    if not finite or not sym <= SYM_TOL:
        why = 'non-finite reduced system' if not finite else f'asymmetric reduced system ({sym:.1e} > {SYM_TOL:.1e})'
        return None, dict(diag, factorization='refused: ' + why), None, A
    A = A + A.T                                             # symmetric part 0.5 (A + A^T): one allocation, halved in place
    A.mul_(0.5)
    d = A.diagonal()
    if not bool((d > 0).all()):
        return None, dict(diag, factorization='not positive definite (nonpositive diagonal)'), None, A
    s = d.rsqrt()
    As = A * s[:, None]                                     # S A S: one allocation, scaled in place
    As.mul_(s[None, :])
    norm_As = _norm1(As)
    t0 = time.time()
    Lf, info = torch.linalg.cholesky_ex(As)
    del As
    if int(info) != 0:
        return None, dict(diag, factorization=f'not positive definite (leading minor {int(info)})'), None, A

    def solve(v):
        v2 = v[:, None] if v.dim() == 1 else v
        y = s[:, None] * torch.cholesky_solve(s[:, None] * v2, Lf)
        return y[:, 0] if v.dim() == 1 else y
    x = solve(b)
    for _ in range(2):                                      # refinement on the dense system (no pass over the cache)
        x = x + solve(b - A @ x)
    diag.update(factorization='cholesky', factor_seconds=time.time() - t0,
                condition_estimate_equilibrated=_cond1(lambda v: torch.cholesky_solve(v, Lf), norm_As, n, A.device),
                condition_estimate_A=_cond1(solve, _norm1(A), n, A.device),
                condition_norm='1-norm estimate (Hager / Higham, LAPACK xPOCON)',
                dense_residual=_rel(_nrm(b - A @ x), _nrm(b)))
    return x, diag, solve, A


def verify_L(rp, L, lam):
    """Fresh relative residual ||rhs - RankProblem.operator(L)|| / ||rhs|| at the D of rp, rhs recomputed by
    RankProblem.rhs. An exactly zero rhs (every entry 0: max-abs, never a squared norm that can underflow) gives 0 only for
    an exactly zero residual; norms are scaled (_nrm), so tiny or huge systems are judged correctly."""
    rhs = rp.rhs()
    r = _axpy(-1.0, rp.operator(L, lam), rhs)
    if _amax(rhs) == 0.0:
        return 0.0 if _amax(r) == 0.0 else float('inf')
    return _rel(_nrm(r), _nrm(rhs))


class LSolver:
    """The L solve at fixed D of the output-rank fits (repair). The reduced system by a float64 direct solve on reusable
    statistics when the logged estimate routes it dense, else matrix-free CG (the module's cg_blocks, so a checkpoint
    wrapper may replace it; restarted from its iterate when CG claims tol, i.e. its iteration ended on the recursive
    residual before maxiter, but the fresh residual misses; a wrapper's own fresh 'converged' flag never stops that
    restart). Either way a candidate is converged only when the fresh relative residual
    ||rhs - RankProblem.operator(L)|| / ||rhs|| (rhs recomputed by RankProblem.rhs at the same D) meets tol and its
    directly evaluated objective does not exceed the incumbent's (the warm start, else L = 0); a non-finite incumbent
    objective (a corrupted warm start) cannot be compared, so the candidate is then judged on its fresh residual and
    finite objective alone (recorded). Otherwise it is numerically incomplete with its diagnostics (factorization status,
    symmetry error, condition estimates, dense and streamed residuals, objectives, timing). An exactly zero rhs is detected
    by its largest absolute entry, and every relative residual uses scaled norms (_nrm), so nothing underflows into a
    false convergence. A non-finite warm start is not used to start CG. Statistics are computed once and reused by every
    call (all cycles; with `stats_dir`, every ridge and rank of the same features)."""

    def __init__(self, problem, lam, tol=L_TOL, maxiter=None, precond=True, stats_dir=None):
        self.p, self.lam, self.tol, self.maxiter, self.precond = problem, float(lam), float(tol), maxiter, bool(precond)
        self.stats_dir, self.stats, self.P, self._logged = stats_dir, None, None, set()

    def plan(self, rp):
        if getattr(self.p, 'cache', None) is None or not hasattr(rp, 'N0'):
            return dict(route='cg', reason='no reduced statistics for this problem')
        plan = dense_plan(self.p, rp.ranks)
        if tuple(rp.ranks) not in self._logged:
            self._logged.add(tuple(rp.ranks))
            _log(f'L solve route {plan["route"]}: {plan["unknowns"]} unknowns, {plan["features"]} features, '
                 f'{plan["bytes"] / 2 ** 20:.1f} MiB estimated (dense up to {DENSE_BYTES / 2 ** 20:.0f} MiB), '
                 f'{plan["flops"]:.2e} flop (statistics pass, assembly, factorization)')
        return plan

    def __call__(self, rp, x0=None):
        p, lam, t0 = self.p, self.lam, time.time()
        p0 = getattr(p, 'passes', 0)
        rhs = rp.rhs()                                          # streamed at this D (RankProblem.rhs)
        bn = _nrm(rhs)
        inc = [v.clone() for v in x0] if x0 is not None else [torch.zeros_like(v) for v in rhs]
        plan = self.plan(rp)
        if _amax(rhs) == 0.0:                                   # exactly zero rhs (every entry 0): L = 0, checked exactly
            L = [torch.zeros_like(v) for v in rhs]
            Ax = rp.operator(L, lam)
            info = dict(route='zero_rhs', streamed_residual=0.0 if _amax(Ax) == 0.0 else float('inf'))
        elif plan['route'] == 'dense':
            L, info = self._dense(rp, rhs, bn, inc)
        else:
            L, info = self._cg(rp, rhs, bn, x0)
        e_new, e_inc = rp.value(L, lam)['E'], rp.value(inc, lam)['E']
        comparable = math.isfinite(e_inc)                       # a non-finite incumbent cannot be beaten or compared
        ok = math.isfinite(e_new) and (not comparable or e_new <= e_inc + 1e-12 * max(1.0, abs(e_inc)))
        conv = bool(info['streamed_residual'] <= self.tol and ok)
        info.update(converged=conv, status='converged' if conv else 'numerically_incomplete', tol=self.tol, rhs_norm=bn,
                    objective=e_new, objective_incumbent=e_inc, objective_not_above_incumbent=bool(ok),
                    objective_incumbent_finite=comparable, plan=plan, seconds=time.time() - t0,
                    passes=getattr(p, 'passes', 0) - p0, lambda_f=lam, solver=SOLVER_VERSION)
        if not comparable:
            info['objective_check'] = 'incumbent objective non-finite: judged on the fresh residual and a finite objective'
        return L, info

    def _dense(self, rp, rhs, bn, inc):
        p, lam = self.p, self.lam
        _check(p)
        if self.stats is None:
            self.stats = reduced_stats(p, self.stats_dir)
        st = self.stats
        A, bd = reduced_system(st, rp, lam)
        b = _flat(rhs)
        _check(p)
        x, diag, solve, A = _dense_solve(A, b)
        diag.update(route='dense', statistics=dict(st['meta']), rhs_statistics_gap=_rel(_nrm(bd - b), bn))
        if x is None:
            diag.update(streamed_residual=float('inf'), refinement=[])
            return [v.clone() for v in inc], diag
        hist, best = [], None
        for step in range(REFINE_STEPS + 1):
            L = _unflat(x, p.feats.sizes, rp.ranks)
            r = b - _flat(rp.operator(L, lam))                  # fresh streamed residual (one pass, no h)
            rel = _rel(_nrm(r), bn)
            hist.append(rel)
            if best is None or rel < best[1] or not math.isfinite(best[1]):
                best = (L, rel, x)
            if rel <= self.tol or not math.isfinite(rel) or step == REFINE_STEPS or (step and not rel <= 0.5 * hist[-2]):
                break
            x = x + solve(r)                                    # refinement against the streamed operator
        L, rel, x = best
        q = lambda v: st['sd1'] - 2.0 * float(bd @ v) + float(v @ (A @ v))
        diag.update(streamed_residual=rel, refinement=hist, objective_dense=q(x), objective_dense_incumbent=q(_flat(inc)))
        return L, diag

    def _cg(self, rp, rhs, bn, x0):
        p, lam = self.p, self.lam
        if self.precond and self.P is None:
            self.P = p.preconditioner(lam)
        mv = lambda X: rp.operator(X, lam)
        usable = x0 is None or all(bool(torch.isfinite(v).all()) for v in x0)     # a non-finite warm start is no start
        x, runs = (x0 if usable else None), []
        bound = int(self.maxiter or 10 * sum(v.numel() for v in rhs))           # cg_blocks' iteration bound
        for attempt in range(1 + CG_RESTARTS):
            x, info = cg_blocks(mv, rhs, x, self.tol, self.maxiter, self.P)
            rel = _rel(_nrm(_axpy(-1.0, mv(x), rhs)), bn)
            runs.append(dict(info, fresh_residual=rel))
            # CG claims tol when its iteration ended on the recursive residual before the bound. A wrapper's 'converged'
            # (the checkpoint memo's is already a fresh check) must not decide the restart.
            rec = info.get('rel_residual')
            claimed = int(info.get('iterations', bound)) < bound or (rec is not None and float(rec) <= self.tol)
            if rel <= self.tol or not math.isfinite(rel) or not claimed \
                    or (attempt and not rel <= 0.5 * runs[-2]['fresh_residual']):
                break
        return x, dict(route='cg', streamed_residual=rel, runs=runs, preconditioned=self.P is not None,
                       iterations=sum(int(u.get('iterations', 0)) for u in runs), rel_residual=runs[-1].get('rel_residual'),
                       warm_start='none' if x0 is None else ('used' if usable else 'discarded: non-finite'))


class FitCheckpoint:
    """The resumable state of one output-rank fit (repair "Effective budget and recovery"): phase, completed cycles, D, L,
    e_prev, trace, initialisation record and cumulative seconds and attempts, under the full identity (cache, exact
    features, chunk, ridge, ranks, prior D0 / L0, settings, solver code and feature-row code), in <path>.<digest>.pt, so a
    mismatched state is neither resumed nor overwritten. Resume restores D exactly and uses L only as the warm start /
    incumbent of a freshly verified solve; solver internals are never stored. save() keeps a snapshot (its lists are
    copied), so records appended after a save never leak into the state written at an interruption."""

    def __init__(self, path, problem, lam, ranks, D0, L0, settings):
        self.identity = dict(kind='fit-rank-state', version=SOLVER_VERSION, code=_CODE_SHA, row_code=dict(ROW_CODE),
                             cache=cache_identity(problem.cache), features=[feature_identity(h) for h in problem.feats.heads],
                             K=int(problem.K), chunk=int(problem.chunk), lam=repr(float(lam)), ranks=[int(r) for r in ranks],
                             D0=None if D0 is None else tensors_sha(*D0), L0=None if L0 is None else tensors_sha(*L0),
                             settings=settings, dtype='float64')
        self.key = _digest(self.identity)
        p = Path(path)
        self.path = p.with_name(f'{p.name}.{self.key[:16]}.pt')
        self.dev, self.t0, self.prior, self.attempts, self.last = problem.dev, time.time(), 0.0, 1, None

    def seconds(self):
        return self.prior + time.time() - self.t0

    def load(self):
        if not self.path.exists():
            return None
        z = torch.load(self.path, map_location='cpu', weights_only=True)
        if z.get('key') != self.key:
            return None
        self.prior, self.attempts = float(z['seconds']), int(z['attempts']) + 1
        self.last = {k: v for k, v in z.items() if k not in ('key', 'identity', 'seconds', 'attempts', 'saved')}
        mv = lambda xs: None if xs is None else [x.to(self.dev, F64) for x in xs]
        return dict(z, D=mv(z['D']), L=mv(z['L']))

    def stage(self, phase, **fields):
        """Keep the current consistent state as the one to write (a snapshot: its lists are copied) without writing it; the
        statistics path stages every cycle and writes periodically, at phase changes and at an interruption."""
        self.last = dict({k: list(v) if isinstance(v, list) else v for k, v in fields.items()}, phase=phase)

    def save(self, phase, **fields):
        self.stage(phase, **fields)
        self.write()

    def write(self):
        if self.last is not None:
            _save(M._plain(dict(self.last, key=self.key, identity=self.identity, seconds=self.seconds(),
                                attempts=self.attempts, saved=time.time())), self.path)


def _kept(Lin, Lc, info):
    """Of a numerically incomplete L solve's candidate and its incumbent at the same D (the warm start, else L = 0), the one
    with the lower directly evaluated objective (the candidate when the incumbent's objective is not finite): (L, which, E)."""
    e_c, e_i = info['objective'], info['objective_incumbent']
    if math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i):
        return ([v.clone() for v in Lin] if Lin is not None else [torch.zeros_like(v) for v in Lc]), 'incumbent', e_i
    return Lc, 'candidate', e_c


def _route_of(problem, ranks):
    """'dense' when LSolver's plan routes an L solve at these ranks to the reduced direct solve (its statistics exist), else
    'cg' (the same dense_plan that LSolver.plan logs)."""
    if getattr(problem, 'cache', None) is None:
        return 'cg'
    return dense_plan(problem, ranks)['route']


def _trace_add(rows, row):
    """Append a statistics-path cycle row, keeping all of the first TRACE_HEAD cycles, every TRACE_EVERY-th and the last
    TRACE_TAIL: the row that leaves the window of the last TRACE_TAIL cycles is dropped unless the first two rules keep it
    (rows are in cycle order and the window holds consecutive cycles, so it sits TRACE_TAIL + 1 from the end)."""
    rows.append(row)
    j = int(row['cycle']) - TRACE_TAIL
    if j >= TRACE_HEAD and j % TRACE_EVERY and len(rows) > TRACE_TAIL and int(rows[-(TRACE_TAIL + 1)]['cycle']) == j:
        del rows[-(TRACE_TAIL + 1)]


def _stats_objective(stats, rp, lam, Ls):
    """The statistics objective sum g d1 - 2 rhs^T x + x^T A x of x = vec(L) at the D of rp (the reduced system's quadratic,
    LSolver's objective_dense; symmetric part of A)."""
    A, bd = reduced_system(stats, rp, lam)
    A = 0.5 * (A + A.T)
    x = _flat(Ls)
    return stats['sd1'] - 2.0 * float(bd @ x) + float(x @ (A @ x))


def _stats_L(stats, rp, lam, tol, inc):
    """An L solve of the statistics path at the fixed D of rp (cycles after the first): the reduced system assembled from the
    statistics (reduced_system) and solved by the same equilibrated float64 Cholesky with bounded dense refinement
    (_dense_solve), with the statistics rhs and no pass over the rows. Accepted when the dense-system residual meets tol and
    the statistics objective sum g d1 - 2 rhs^T x + x^T A x is finite and not above the incumbent's (the previous L at this
    D) beyond 1e-12 relative (LSolver's comparison). Returns (L, or None when the factorization is refused, record)."""
    A, bd = reduced_system(stats, rp, lam)
    x, diag, _, A = _dense_solve(A, bd)
    q = lambda v: stats['sd1'] - 2.0 * float(bd @ v) + float(v @ (A @ v))
    e_inc = float(stats['sd1']) if inc is None else q(_flat(inc))
    if x is None:
        return None, dict(diag, accepted=False, objective=float('nan'), objective_incumbent=e_inc,
                          dense_residual=float('nan'))
    e = q(x)
    ok = math.isfinite(e) and (not math.isfinite(e_inc) or e <= e_inc + 1e-12 * max(1.0, abs(e_inc)))
    return _unflat(x, rp.p.feats.sizes, rp.ranks), dict(diag, accepted=bool(diag['dense_residual'] <= tol and ok),
                                                        objective=e, objective_incumbent=e_inc,
                                                        objective_not_above_incumbent=bool(ok))


def _final_verification(info, E_s, q_f, first, tol):
    """The checks of a statistics-path fit's final L (repair round 3): its streamed solve converged (LSolver: fresh streamed
    residual <= tol, rhs recomputed, objective not above the incumbent at that D), its streamed objective E_s agrees with
    its statistics objective q_f within OBJ_GAP_TOL (relative to E_s) and does not exceed, beyond 1e-12 relative, the
    streamed objective of cycle 0's verified L nor the starting point of cycle 0 (D0 with the warm start, else L = 0; skipped
    when that is not finite, as in LSolver)."""
    e0, e_start = first['E_after_L'], first['cg'].get('objective_incumbent')
    gap = _rel(abs(E_s - q_f), abs(E_s)) if math.isfinite(E_s) and math.isfinite(q_f) else float('nan')
    lim = lambda e: e + 1e-12 * max(1.0, abs(e))
    checks = dict(streamed_residual=bool(info['converged']), objective_gap=bool(gap <= OBJ_GAP_TOL),
                  not_above_cycle0=bool(math.isfinite(E_s) and E_s <= lim(e0)),
                  not_above_start=bool(e_start is None or not math.isfinite(e_start) or E_s <= lim(e_start)))
    failed = [k for k, v in checks.items() if not v]
    return dict(passed=not failed, failed=', '.join(failed) or None, checks=checks,
                streamed_residual=info['streamed_residual'], tol=float(tol), objective_streamed=E_s,
                objective_statistics=q_f, objective_gap=gap, objective_gap_tol=OBJ_GAP_TOL, objective_cycle0=e0,
                objective_start=e_start)


def _fit_statistics(problem, lam, rp, solve, ck, saved, Lstart, inits, cap, d_iters, rel_stop, tol, stats_dir, t_call):
    """The cycles of fit_rank on the statistics path (see fit_rank). Fit-state phases: 'initialized' (before cycle 0),
    'stats' (the alternation at the start of cycle `cycle`: that cycle's D, the previous cycle's L as its incumbent; staged
    every cycle, written at least every FIT_CHECKPOINT_S, at the phase change and at an interruption), 'refresh' (the
    stopping rule met: the final refresh and verification remain), 'final'. Resuming from a phase reproduces the
    uninterrupted trajectory: every later step depends only on the staged D, L, e_prev and the statistics."""
    K = problem.K
    full = all(r == K for r in rp.ranks)
    phase = 'initialized' if saved is None else saved['phase']
    L, trace, e_prev, cyc, first, ver = Lstart, [], None, 0, None, None
    converged, reason, alt_s, alt_n = False, 'cycle budget exhausted', 0.0, 0
    if phase != 'initialized':                              # only a 'final' state can carry converged = True
        L, trace, e_prev, cyc = saved['L'], list(saved['trace']), saved['e_prev'], int(saved['cycle'])
        first, ver, reason = saved['first'], saved['verification'], saved['reason']
        converged = phase == 'final' and bool(saved['converged'])
        alt_s, alt_n = float(saved['alt_seconds']), int(saved['alt_cycles'])

    def stage(ph, write=True):
        if ck is not None:
            ck.stage(ph, D=rp.D, L=L, inits=inits, cycle=cyc, trace=trace, e_prev=e_prev, first=first, verification=ver,
                     converged=converged, reason=reason, alt_seconds=alt_s, alt_cycles=alt_n, route='statistics', cap=cap)
            if write:
                ck.write()

    def stats_of():
        if solve.stats is None:
            solve.stats = reduced_stats(problem, stats_dir)
        return solve.stats

    if phase == 'final':                                    # finished before: only its fresh verification remains
        if converged:
            rel = verify_L(rp, L, lam)
            if not rel <= tol:
                converged, reason = False, f'resumed final L misses its fresh residual ({rel:.2e} > {tol:.0e})'
    if phase == 'initialized' and cap < 1:                  # no cycle at all (as the streamed loop with cycles=0)
        phase = 'done'
    if phase == 'initialized':                              # cycle 0: LSolver, streamed verification at the starting D
        p0 = problem.passes
        Lin = L
        L, info = solve(rp, L)
        if not info['converged']:                           # before any D step: an incomplete L never feeds one
            L, which, eL = _kept(Lin, L, info)
            trace.append(dict(cycle=0, E_after_L=eL, E_after_D=None, d_accepted=0, cg=info, passes=problem.passes - p0,
                              L_returned=which, route='streamed'))
            cyc, reason, phase = 1, 'L solve numerically incomplete', 'done'
        else:
            st = stats_of()
            q0 = info.get('objective_dense')
            q0 = _stats_objective(st, rp, lam, L) if q0 is None else q0
            eL = info['objective']
            nacc, e0, e1 = (0, eL, eL) if full else rp.step_D(L, lam, d_iters, stats=st)
            first = dict(cycle=0, E_after_L=eL, E_after_D=e1, d_accepted=nacc, cg=info, passes=problem.passes - p0,
                         route='streamed', E_after_L_statistics=q0, objective_statistics_gap=_rel(abs(eL - q0), abs(eL)),
                         E_before_D_statistics=e0)
            trace.append(first)
            cyc = 1
            if full or nacc == 0:                           # D unchanged: cycle 0's verified L is the final L
                reason, phase = 'full output solve' if full else 'stationary D step', 'verify0'
            else:
                e_prev, phase = e1, 'stats'
                stage('stats')
    if phase == 'stats':                                    # the alternation from the statistics
        st = stats_of()
        last, rule = time.time(), False
        while cyc < cap:
            _check(problem)                                 # the budget session, every cycle (reserve 0 inside a fit)
            tc = time.time()
            Lin = L
            Lc, rec = _stats_L(st, rp, lam, tol, Lin)
            if not rec['accepted']:                         # before any D step; of candidate and incumbent the lower one
                e_c, e_i = rec['objective'], rec['objective_incumbent']
                if Lc is None or (math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i)):
                    L, which, eL = Lin, 'incumbent', e_i
                else:
                    L, which, eL = Lc, 'candidate', e_c
                _trace_add(trace, dict(cycle=cyc, E_after_L=eL, E_after_D=None, d_accepted=0,
                                       dense_residual=rec['dense_residual'], L_returned=which, solve=rec))
                cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
                reason, phase = 'L solve numerically incomplete (statistics path)', 'done'
                break
            L = Lc
            nacc, e0, e1 = rp.step_D(L, lam, d_iters, stats=st)
            _trace_add(trace, dict(cycle=cyc, E_after_L=rec['objective'], E_after_D=e1, d_accepted=nacc,
                                   dense_residual=rec['dense_residual']))
            cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
            if e_prev - e1 <= rel_stop * abs(e1) or nacc == 0:   # the rule; converged only after the verification
                rule = True
                reason = 'stationary D step' if nacc == 0 else 'relative objective convergence'
                break
            gain, e_prev = (e_prev - e1) / abs(e1), e1
            if time.time() - last >= FIT_CHECKPOINT_S:
                stage('stats')
                last = time.time()
                _log(f'statistics path: {cyc} cycles, E {e1!r}, relative gain {gain:.2e}, '
                     f'{alt_s / max(alt_n, 1):.3f} s per cycle (cap {cap})')
            else:
                stage('stats', write=False)
        if phase == 'stats':
            phase = 'refresh' if rule else 'done'
            if rule:
                stage('refresh')
    if phase == 'refresh':                                  # the final refresh at the final D, streamed-verified
        p0 = problem.passes
        Lin = L
        L, info = solve(rp, L)
        rec = dict(cycle=cyc - 1, final_L=True, cg=info, E_after_L=info['objective'], passes=problem.passes - p0)
        which = 'candidate'
        if not info['converged']:
            L, which, rec['E_after_L'] = _kept(Lin, L, info)
            rec['L_returned'] = which
        q_f = info.get('objective_dense' if which == 'candidate' else 'objective_dense_incumbent')
        q_f = _stats_objective(stats_of(), rp, lam, L) if q_f is None else q_f
        ver = _final_verification(info, rec['E_after_L'], q_f, first, tol)
        rec['verification'] = ver
        trace.append(rec)
    elif phase == 'verify0':
        ver = _final_verification(first['cg'], first['E_after_L'], first['E_after_L_statistics'], first, tol)
    if phase in ('refresh', 'verify0'):                     # the rule was met: converged only on a passed verification
        converged = bool(ver['passed'])
        if not converged:
            reason = f'final streamed verification failed ({ver["failed"]})'
    stage('final')
    value = rp.value(L, lam)                                # inside: an interruption here carries the final state
    return dict(L=L, D=rp.D, value=value, trace=trace, init=inits, ranks=rp.ranks, lambda_f=float(lam),
                converged=converged, reason=reason, cycles=cyc,
                statistics=None if solve.stats is None else dict(solve.stats['meta']),
                seconds_total=None if ck is None else ck.seconds(), state=None if ck is None else str(ck.path),
                route='statistics', cap=int(cap), seconds=time.time() - t_call, verification=ver,
                alternation=dict(cycles=alt_n, seconds=alt_s, seconds_per_cycle=alt_s / alt_n if alt_n else None,
                                 trace_rows=len(trace), trace_policy=TRACE_POLICY))


def fit_rank(problem, lam, ranks, D0=None, L0=None, cycles=20, d_iters=20, tol=1e-10, cg_tol=L_TOL, maxiter=None,
             precond=True, rel_stop=1e-9, purpose=SVD_PURPOSE, stats_dir=None, state=None, stats_cycles=STATS_CYCLES,
             route='auto'):
    """Fit U_b = L_b D_b^T at output ranks `ranks` (an int or one per head; amendment §2.4): D initialised from the
    cross-moment (init_D) or grown from an incumbent D0 (its residual outside D0; the incumbent L0 gains zero columns, so
    the start reproduces the incumbent fit); then cycles of the L solve at fixed D (the head normal equation with
    D^T M_i D and D^T h_i, all heads jointly) and the D step at fixed L (Stiefel, accepted on the directly evaluated E),
    until E improves by less than rel_stop (relative) in a cycle or `cycles` is reached. At r = H + Q, D is square and the
    L solve alone gives the unrestricted optimum. Both L solves (every cycle and the final refresh after a D change) go
    through LSolver at target cg_tol (repair); a solve that misses it ends the fit numerically incomplete at once, checked
    before any D step (an unconverged L never feeds a D step), with its diagnostics in the trace; of its candidate and the
    incumbent at that D the one with the lower directly evaluated objective is returned (trace 'L_returned'). With `state`
    (a path prefix) the fit state is checkpointed after the initialisation, every L solve, every cycle and at the end
    (FitCheckpoint) and resumed on an exact identity match; a resumed final L is accepted only on its fresh residual; a
    budget interruption propagates (never a return value) with the fit-state path as its checkpoint. Returns dict(L, D,
    value, trace, init, ranks, lambda_f, converged, reason, cycles, statistics, seconds_total, state, route, cap, seconds).

    Statistics path (repair round 3; route 'auto' whenever LSolver's plan routes these ranks dense, 'statistics' to require
    it, 'streamed' for the per-cycle streamed solves above on every route): the same cycles, the same stopping rule and the
    same step_D, computed from LSolver's exact float64 statistics. Cycle 0's L solve is LSolver's (fresh streamed residual at
    the starting D, rhs gap and statistics objective recorded); every D step (cycle 0's included) takes its statistics from
    RankProblem.d_stats_reduced; the L solves of later cycles are the same reduced dense solve with the statistics rhs
    (_stats_L), accepted on the dense-system residual (cg_tol) and a finite statistics objective not above the incumbent's,
    with no pass over the rows. The cap is `stats_cycles` (STATS_CYCLES, separate from `cycles`); the budget is checked every
    cycle and the fit state (D, L, cycle, compact trace) is written at least every FIT_CHECKPOINT_S, at phase changes and at
    an interruption, and resumes the uninterrupted trajectory. When the rule is met, the final L is LSolver's refresh at the
    final D (fresh streamed residual, bounded refinement against the streamed operator; cycle 0's verified L when D never
    changed) and must also have a streamed objective within OBJ_GAP_TOL of its statistics objective and not above cycle 0's
    streamed objective nor cycle 0's starting point (_final_verification, result 'verification'); a failure is numerically
    incomplete. Its trace keeps cycle 0's full record, compact rows (cycle, E_after_L, E_after_D, d_accepted,
    dense_residual; TRACE_POLICY) and the full record of the final refresh; the result records route='statistics', the cap,
    the cycles and the seconds (also of the alternation alone). A CG-routed fit is unchanged."""
    feats, K = problem.feats, problem.K
    nb = len(feats.sizes)
    ranks = [min(int(r), K) for r in (ranks if isinstance(ranks, (list, tuple)) else [ranks] * nb)]
    if route not in ('auto', 'streamed', 'statistics'):
        raise ValueError(f'unknown fit route {route!r} (auto, streamed or statistics)')
    use_stats = route != 'streamed' and _route_of(problem, ranks) == 'dense'
    if route == 'statistics' and not use_stats:
        raise ValueError('the statistics path needs the reduced dense route of LSolver; this fit routes its L solves to CG')
    settings = dict(cycles=int(cycles), d_iters=int(d_iters), cg_tol=float(cg_tol), maxiter=maxiter, precond=bool(precond),
                    rel_stop=float(rel_stop), purpose=purpose)
    if use_stats:
        settings.update(route='statistics', cap=int(stats_cycles))
    ck = None if state is None else FitCheckpoint(state, problem, lam, ranks, D0, L0, settings)
    t_call = time.time()
    saved = None if ck is None else ck.load()
    if saved is None:
        D, inits, Lstart = [], [], None
        for b in range(nb):
            if D0 is not None and D0[b].shape[1] >= ranks[b]:
                D.append(D0[b][:, :ranks[b]].to(problem.dev, F64))
                inits.append(dict(head=b, rank=ranks[b], kept=True))
                continue
            old = None if D0 is None else D0[b].to(problem.dev, F64)
            if ranks[b] == K and old is None:
                D.append(torch.eye(K, dtype=F64, device=problem.dev))
                inits.append(dict(head=b, rank=K, identity=True))
                continue
            new, info = init_D(problem, b, ranks[b] - (0 if old is None else old.shape[1]), exclude=old, purpose=purpose)
            D.append(new if old is None else torch.cat([old, new], 1))
            inits.append(info)
        if L0 is not None:
            Lstart = [torch.cat([L0[b].to(problem.dev, F64),
                                 torch.zeros(L0[b].shape[0], D[b].shape[1] - L0[b].shape[1], dtype=F64, device=problem.dev)], 1)
                      [:, :D[b].shape[1]] for b in range(nb)]
        if ck is not None:
            ck.save('initialized', D=D, L=Lstart, inits=inits, cycle=0, trace=[], e_prev=None, converged=False,
                    reason='cycle budget exhausted')
    else:
        D, inits, Lstart = saved['D'], saved['inits'], saved['L']
    rp = RankProblem(problem, D)
    solve = LSolver(problem, lam, cg_tol, maxiter, precond, stats_dir)
    if use_stats:
        try:
            return _fit_statistics(problem, lam, rp, solve, ck, saved, Lstart, inits, int(stats_cycles), d_iters, rel_stop,
                                   cg_tol, stats_dir, t_call)
        except Exception as error:
            if ck is not None:
                try:
                    ck.write()                                  # the last consistent state, with its seconds and attempts
                except Exception:
                    pass
                if getattr(error, 'checkpoint', 0) is None:
                    error.checkpoint = str(ck.path)
            raise
    trace, L, e_prev = [], Lstart, None
    converged=False;reason='cycle budget exhausted';completed_cycles=0
    first = 0
    if saved is not None and saved['phase'] != 'initialized':
        trace, e_prev, completed_cycles = list(saved['trace']), saved['e_prev'], int(saved['cycle'])
        converged, reason, first = bool(saved['converged']), saved['reason'], completed_cycles
    try:
        if saved is not None and saved['phase'] == 'final':
            first = int(cycles)                                 # finished before: only its fresh verification remains
            if converged:
                rel = verify_L(rp, L, lam)
                if not rel <= cg_tol:
                    converged, reason = False, f'resumed final L misses its fresh residual ({rel:.2e} > {cg_tol:.0e})'
        for cyc in range(first, int(cycles)):
            p0 = problem.passes
            Lin = L
            L, info = solve(rp, L)
            if ck is not None:
                ck.save('L', D=rp.D, L=L, inits=inits, cycle=cyc, trace=trace, e_prev=e_prev, converged=False, reason=reason)
            if not info['converged']:                           # before any D step: an incomplete L never feeds one
                L, which, eL = _kept(Lin, L, info)
                trace.append(dict(cycle=cyc, E_after_L=eL, E_after_D=None, d_accepted=0, cg=info,
                                  passes=problem.passes - p0, L_returned=which))
                completed_cycles = cyc + 1
                reason = 'L solve numerically incomplete'
                break
            eL = info['objective']
            full = all(r == K for r in rp.ranks)
            nacc, e0, e1 = (0, eL, eL) if full else rp.step_D(L, lam, d_iters)
            trace.append(dict(cycle=cyc, E_after_L=eL, E_after_D=e1, d_accepted=nacc, cg=info, passes=problem.passes - p0))
            completed_cycles=cyc+1
            if full or (e_prev is not None and e_prev - e1 <= rel_stop * abs(e1)) or nacc == 0:
                converged=True;reason='full output solve' if full else ('stationary D step' if nacc==0 else 'relative objective convergence')
                if not full and nacc:
                    Lin = L
                    L, info = solve(rp, L)
                    rec = dict(cycle=cyc, final_L=True, cg=info, E_after_L=info['objective'])
                    if not info['converged']:
                        L, rec['L_returned'], rec['E_after_L'] = _kept(Lin, L, info)
                        converged=False;reason='final L solve numerically incomplete'
                    trace.append(rec)
                break
            e_prev = e1
            if ck is not None:
                ck.save('cycle', D=rp.D, L=L, inits=inits, cycle=completed_cycles, trace=trace, e_prev=e_prev,
                        converged=False, reason=reason)
        if ck is not None:
            ck.save('final', D=rp.D, L=L, inits=inits, cycle=completed_cycles, trace=trace, e_prev=e_prev,
                    converged=converged, reason=reason)
        value = rp.value(L, lam)                                # inside: an interruption here carries the final state
    except Exception as error:
        if ck is not None:
            try:
                ck.write()                                      # the last consistent state, with its seconds and attempts
            except Exception:
                pass
            if getattr(error, 'checkpoint', 0) is None:
                error.checkpoint = str(ck.path)
        raise
    return dict(L=L, D=rp.D, value=value, trace=trace, init=inits, ranks=rp.ranks, lambda_f=float(lam),
                converged=converged,reason=reason,cycles=completed_cycles,
                statistics=None if solve.stats is None else dict(solve.stats['meta']),
                seconds_total=None if ck is None else ck.seconds(), state=None if ck is None else str(ck.path),
                route='streamed', cap=int(cycles), seconds=time.time() - t_call)


# ============================================================================================================ head model
class Heads:
    """A fitted geographic head model in the sense of model.State (kind 'heads'): features of several heads with
    unrestricted coefficients U_b (m_b, H+Q) or the output-rank form U_b = L_b D_b^T. f(s) = sum_b phi_b(s) U_b is the
    field coefficient of amendment §1.3 item 2 (zero rows for non-finite coordinates, R55); penalty() = sum_b ||U_b||^2
    (= ||L_b||^2 under D^T D = I). The whitening is applied to the coefficients once, at construction."""
    kind = 'heads'

    def __init__(self, heads, width, U=None, L=None, D=None):
        self.feats = heads if isinstance(heads, Features) else Features(heads)
        self.width = int(width)
        dev = self.feats.device
        if L is not None:
            self.L = [x.to(dev, F64) for x in L]
            self.D = [x.to(dev, F64) for x in D]
            self.U = None
            self._beta = self.feats.to_beta(self.L)
        else:
            self.U = self.feats.zeros(width) if U is None else [x.to(dev, F64) for x in U]
            self.L = self.D = None
            self._beta = self.feats.to_beta(self.U)
        for x in (self.D or self.U):
            if x.shape[-2 if self.D is not None else -1] != self.width:
                raise ValueError('head coefficients do not match the state width H + Q')

    @property
    def heads(self):
        return self.feats.heads

    @property
    def m(self):
        return self.feats.m

    @property
    def device(self):
        return self.feats.device

    def require_centred(self):
        return self                                    # Features refuses uncentred heads at construction

    def f(self, coords):
        if coords is None:
            raise ValueError('head prediction needs the coordinates of the views (R55 applies to non-finite rows only)')
        rows = self.feats.rows(coords)
        if self.L is None:
            return self.feats.mm(rows, self._beta)
        out = 0.0
        for r, b, d in zip(rows, self._beta, self.D):
            out = out + G.fmm(r, b) @ d.T
        return out

    def penalty(self):
        return sum((x * x).sum() for x in (self.U if self.L is None else self.L))

    def dense_U(self):
        """U_b as dense (m_b, H+Q) blocks (small problems; the rank form is expanded)."""
        return list(self.U) if self.L is None else [l @ d.T for l, d in zip(self.L, self.D)]

    def with_U(self, U):
        return Heads(self.feats, self.width, U=U)

    def with_rank(self, L, D):
        return Heads(self.feats, self.width, L=L, D=D)

    def copy(self):
        if self.L is None:
            return Heads(self.feats, self.width, U=[u.clone() for u in self.U])
        return Heads(self.feats, self.width, L=[l.clone() for l in self.L], D=[d.clone() for d in self.D])

    def _map(self, fn, width):
        """A new model whose output coordinates are transformed by fn (acting on the last axis of U, the first of D)."""
        if self.L is None:
            return Heads(self.feats, width, U=[fn(u.T).T for u in self.U])
        return Heads(self.feats, width, L=self.L, D=[fn(d) for d in self.D])

    def insert_columns(self, at, k):
        """k zero output coordinates inserted before `at` (rank extension, new q-columns): predictions unchanged; D keeps
        orthonormal columns."""
        def fn(x):
            z = torch.zeros(int(k), x.shape[1], dtype=F64, device=x.device)
            return torch.cat([x[:at], z, x[at:]], 0)
        return self._map(fn, self.width + int(k))

    def rotate_a(self, R, H):
        """U_a -> U_a R for a patch rotation W -> W R (the a-block of the output coordinates; D_a -> R^T D_a)."""
        return self._map(lambda x: torch.cat([R.T @ x[:H], x[H:]], 0), self.width)

    def state_dict(self):
        feats = []
        for h in self.heads:
            feats.append(h.state_dict())
        return dict(kind=self.kind, width=self.width, features=feats,
                    U=None if self.U is None else [u.cpu() for u in self.U],
                    L=None if self.L is None else [l.cpu() for l in self.L],
                    D=None if self.D is None else [d.cpu() for d in self.D])

    @classmethod
    def from_state_dict(cls, sd, device=None):
        heads = []
        for f in sd['features']:
            if f['kind'] == GL.LocalHead.kind:
                heads.append(GL.LocalHead.from_state_dict(f, device))
            elif f['kind'] == G.NystromFeatures.kind:
                heads.append(G.NystromFeatures.from_state_dict(f, device))
            else:
                raise ValueError(f'unknown head features kind {f["kind"]!r}')
        if sd['L'] is not None:
            return cls(heads, sd['width'], L=[x.to(device) for x in sd['L']], D=[x.to(device) for x in sd['D']])
        return cls(heads, sd['width'], U=[x.to(device) for x in sd['U']])


HEAD_LOADERS = {Heads.kind: Heads.from_state_dict}          # looked up by model.state_from_dict


# ============================================================================================================ doubling check
def doubling_check(problem_a, coef_a, problem_b, coef_b, tol=DOUBLING_TOL):
    """Landmark-doubling check quantities on one evaluation cache (amendment §2.3): two head models (smaller and doubled
    landmarks, fitted at the same W / B with the identical raw lambda_f) are evaluated on the identical population;
    |dG| / D_G and the mean observed-field prediction-change energy C[(f_a - f_b)^T M (f_a - f_b)] / D_G must both be <=
    .001, D_G = C_eligible[mean_E ||x - mu_c,train||^2]. coef: a list of U blocks or a Heads model. Both problems must
    share the cache. Returns the quantities and ok (the promotion decisions are compared by the caller)."""
    if problem_a.cache is not problem_b.cache:
        raise ValueError('the doubling check compares both models on the identical population (one cache)')
    fa, fb = _predictor(problem_a, coef_a), _predictor(problem_b, coef_b)
    fp, cache, dev = problem_a.fp, problem_a.cache, problem_a.dev
    tot = dict(ga=0.0, gb=0.0, d1=0.0, en=0.0, g=0.0)
    for a in range(0, cache.N, problem_a.chunk):
        _check(problem_a)
        blk = cache.chunk(slice(a, min(cache.N, a + problem_a.chunk)), dev)
        f1, f2 = fa(blk['coords']), fb(blk['coords'])
        g, h, cells = blk['g'], blk['h'], blk['cells']
        tot['ga'] += float((g * (-2.0 * (h * f1).sum(1) + fp.quad(cells, f1))).sum())
        tot['gb'] += float((g * (-2.0 * (h * f2).sum(1) + fp.quad(cells, f2))).sum())
        tot['en'] += float((g * fp.quad(cells, f1 - f2)).sum())
        tot['d1'] += float((g * blk['d1']).sum())
        tot['g'] += float(g.sum())
    DG = tot['d1'] / tot['g']
    Ga, Gb = (tot['d1'] + tot['ga']) / tot['g'], (tot['d1'] + tot['gb']) / tot['g']
    dG, en = abs(Ga - Gb) / DG, tot['en'] / tot['g'] / DG
    return dict(G_a=Ga, G_b=Gb, D_G=DG, dG_over_DG=dG, change_energy_over_DG=en, tolerance=float(tol),
                ok=bool(dG <= tol and en <= tol), eligible_mass=tot['g'])


def _predictor(problem, coef):
    if isinstance(coef, Heads):
        return coef.f
    return Heads(problem.feats, problem.K, U=coef).f

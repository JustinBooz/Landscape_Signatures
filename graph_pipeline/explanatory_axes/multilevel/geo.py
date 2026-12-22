"""Geographic kernel and global heads of the multilevel axis model (spec §4.3; amendment §2): the Matérn-3/2 kernel,
exact distances, farthest-point landmarks, Nyström features with capture/view-weighted centring and Cholesky whitening,
the omitted-kernel-energy diagnostic, sparse centred rows, conjugate gradients, and the bank of GLOBAL Nyström heads.

After the amendment of 2026-10-02 the registered representation is the smoothly overlapping local Nyström windows of
geo_local.py (rule kind 'local_nystrom_windows', amendment §2.2), fitted by the matrix-free head solvers of geo_heads.py
under F_geo = C[delta_i L_i(f(s_i))] + lambda_f sum_b ||U_b||^2 with data weight exactly omega_i delta_i (amendment §1).
"A global Nyström head is allowed only if it passes the same numerical checks" (amendment §2.2): the HeadBank here is
that global alternative (global_bank), a head model in the sense of model.State (f, penalty, width, insert_columns,
rotate_a, copy, state_dict). The superseded head ridge on frozen coefficients with kappa weights is removed. Production
use needs the certified amendments: `representation_rule(gen)` (local_geographic_representation) and
`geo_weight_rule(gen)` (shrinkage_vs_geographic_weight); the smoke runs the recorded design uncertified only behind
--placeholder-amendments.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §1, §2; "spec" v2/multilevel_axis_model_design_20261001.md
§4.3; "review" v2/multilevel_axis_plan_review_20261002.md; "solver" design_notes_20261002/solver_engine_review.md (a8, a9,
I5); readings R55, R68, R70, R71 of config.READINGS.
"""
from __future__ import annotations
import hashlib
import math

import numpy as np
import torch

from . import config as C

F64 = torch.float64
SQRT3 = math.sqrt(3.0)
JITTER = float(C.CONTRACT['kernel_jitter']['value'])


# ------------------------------------------------------------------------------------------------------------ kernel
def matern32(r, length):
    """k_l(r) = (1 + sqrt(3) r/l) exp(-sqrt(3) r/l), r in metres of EPSG:2056 (spec §4.3)."""
    z = SQRT3 * r / float(length)
    return (1.0 + z) * torch.exp(-z)


def dist(a, b):
    """(n, m) Euclidean distances by explicit coordinate differences in float64 (no Gram expansion: registered lengths
    reach 0.6 m, where |a|^2 + |b|^2 - 2ab loses the metres at LV95 magnitudes)."""
    a = a.to(F64)
    b = b.to(a.device, F64)
    out = torch.empty(a.shape[0], b.shape[0], dtype=F64, device=a.device)
    step = max(1, (1 << 23) // max(1, b.shape[0]))
    for i in range(0, a.shape[0], step):
        out[i:i + step] = torch.sqrt(((a[i:i + step, None, :] - b[None, :, :]) ** 2).sum(-1))
    return out


def landmarks_fpt(coords_pool, m, start=0):
    """Farthest-point traversal of a training-only candidate pool (spec §4.3): landmark k+1 is the pool point farthest from
    landmarks 1..k (first index on ties), so prefixes form the fixed nested hierarchy (256, doubled for the approximation
    check). `start` is the pool index of the first landmark; the spec leaves it open (solver I15), callers record it.
    Returns (index (m,), covering radius after each pick (m,), distance of each pool point to its nearest landmark (P,))."""
    pool = coords_pool.to(F64)
    P = pool.shape[0]
    m = min(int(m), P)
    idx = torch.empty(m, dtype=torch.int64, device=pool.device)
    rad = torch.empty(m, dtype=F64, device=pool.device)
    mind = torch.full((P,), float('inf'), dtype=F64, device=pool.device)
    j = int(start)
    for k in range(m):
        idx[k] = j
        mind = torch.minimum(mind, torch.sqrt(((pool - pool[j]) ** 2).sum(1)))
        j = int(torch.argmax(mind))
        rad[k] = mind[j]
    return idx, rad, mind


# ------------------------------------------------------------------------------------------------------------ rows
class SparseRows:
    """Centred sparse feature rows Phi_c = known * (Phi - 1 center^T), Phi a CSR (V, m) tensor (zero rows where the
    coordinate is missing). Only products are formed, so the centring never densifies the rows."""

    def __init__(self, csr, center=None, known=None):
        self.csr = csr
        V, m = csr.shape
        self.center = torch.zeros(m, dtype=F64, device=csr.device) if center is None else center.to(F64)
        self.known = torch.ones(V, dtype=torch.bool, device=csr.device) if known is None else known
        self.shape = (V, m)

    def mm(self, X):
        k = self.known.to(F64)[:, None]
        return torch.sparse.mm(self.csr, X) - k * (self.center @ X)[None, :]

    def tmm(self, Y):
        k = self.known.to(F64)
        return torch.sparse.mm(self.csr.t(), Y) - self.center[:, None] * (k @ Y)[None, :]

    def gram(self, w):
        """Phi_c^T diag(w) Phi_c as a dense (m, m) matrix: a sparse-by-sparse product of the rows (never densified) plus
        rank-one corrections for the centring. Dense (m, m) suits moderate m; larger m needs matrix-free solves (cg)."""
        wk = w.to(F64) * self.known.to(F64)
        crow, col, vals = self.csr.crow_indices(), self.csr.col_indices(), self.csr.values()
        scaled = torch.sparse_csr_tensor(crow, col, vals * wk.repeat_interleave(crow[1:] - crow[:-1]), self.shape)
        G = torch.sparse.mm(self.csr.t().to_sparse_coo(), scaled.to_sparse_coo()).to_dense()
        g = self.tmm(wk[:, None])[:, 0] + self.center * wk.sum()           # Phi^T w (uncentred)
        c = self.center
        return G - torch.outer(c, g) - torch.outer(g, c) + wk.sum() * torch.outer(c, c)


def fmm(phi, X):
    """Phi X for dense or SparseRows feature rows."""
    return phi.mm(X) if isinstance(phi, SparseRows) else phi @ X


def ftmm(phi, Y):
    """Phi^T Y for dense or SparseRows feature rows."""
    return phi.tmm(Y) if isinstance(phi, SparseRows) else phi.T @ Y


def fgram(phi, w):
    """Phi^T diag(w) Phi (dense (m, m))."""
    return phi.gram(w) if isinstance(phi, SparseRows) else phi.T @ (w.to(F64)[:, None] * phi)


def fcat(blocks):
    """Concatenate per-head rows along features (dense stays dense; any sparse block makes the result SparseRows)."""
    if len(blocks) == 1:
        return blocks[0]
    native = [b for b in blocks if isinstance(b, SparseRows)]
    if not native:
        return torch.cat(blocks, 1)
    known = native[0].known
    if any(not torch.equal(b.known, known) for b in native[1:]):
        raise ValueError('heads disagree on which coordinates are known')
    # dense blocks are already centred (zero centre), so the shared known mask leaves them unchanged
    sp = [b if isinstance(b, SparseRows) else SparseRows(b.to_sparse_csr(), known=known) for b in blocks]
    csr = torch.cat([b.csr.to_sparse_coo() for b in sp], 1).to_sparse_csr()
    return SparseRows(csr, torch.cat([b.center for b in sp]), known)


# ------------------------------------------------------------------------------------------------------------ solves
def cg(matvec, rhs, x0=None, tol=1e-12, maxiter=None):
    """Conjugate gradients for an SPD linear operator on matrices (Frobenius inner product), float64.
    Returns (X, info) with iterations and the final relative residual."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs - matvec(x)
    p = r.clone()
    rr = (r * r).sum()
    b2 = max(float((rhs * rhs).sum()), 1e-300)
    maxiter = maxiter or 10 * rhs.numel()
    it = 0
    while it < maxiter and float(rr) > tol * tol * b2:
        Ap = matvec(p)
        alpha = rr / (p * Ap).sum()
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = (r * r).sum()
        p = r + (rr_new / rr) * p
        rr = rr_new
        it += 1
    return x, dict(iterations=it, rel_residual=math.sqrt(float(rr) / b2))


def spd_solve(A, shift, rhs, method='dense', tol=1e-12, maxiter=None):
    """(A + shift I) X = rhs for symmetric positive (semi)definite A, dense or sparse: exact Cholesky ('dense'; pseudoinverse
    fallback recorded by the caller through a NaN-free result) or conjugate gradients ('cg', never forms a factor)."""
    m = rhs.shape[0]
    if method == 'cg' or (A.is_sparse or A.layout == torch.sparse_csr):
        mv = (lambda X: torch.sparse.mm(A, X) + shift * X) if (A.is_sparse or A.layout == torch.sparse_csr) \
            else (lambda X: A @ X + shift * X)
        return cg(mv, rhs, tol=tol, maxiter=maxiter)[0]
    M = A + shift * torch.eye(m, dtype=F64, device=A.device)
    L, info = torch.linalg.cholesky_ex(M)
    if int(info) == 0:
        return torch.cholesky_solve(rhs, L)
    return torch.linalg.pinv(M, hermitian=True) @ rhs


# ------------------------------------------------------------------------------------------------------------ features
class Features:
    """Finite geographic feature map phi(s) of one head, in the coordinates where the head penalty is ||U||_F^2 (spec
    §4.3: the RKHS ridge of the finite approximation), centred so that C_known[phi] = 0, with zero rows where the
    coordinate is missing (f = 0 there, R55). Rows are dense (V, m) or SparseRows. A head is centred once and is then
    immutable: re-centring on another stream makes a new head (with_centring), so banks and states that share a head never
    see it move (copy-on-write)."""
    kind = 'abstract'
    m = 0
    centred = False

    @property
    def device(self):
        raise NotImplementedError

    def phi(self, coords):
        raise NotImplementedError

    def transform(self, U):
        """Coefficient transform evaluated once per head update and held by the bank (generic: U itself)."""
        return U

    def apply(self, coords, t):
        """f(s) from the transformed coefficients t."""
        return fmm(self.phi(coords), t)

    def f(self, coords, U):
        return self.apply(coords, self.transform(U))

    def centring_sums(self, coords, weight):
        raise NotImplementedError

    def set_centring(self, sum_k, sum_w):
        raise NotImplementedError

    def with_centring(self, sum_k, sum_w):
        """A new head equal to this one but centred by (sum_k, sum_w); this head is left unchanged."""
        raise NotImplementedError

    def fit_centring(self, coords, weight):
        """Centre a fresh head in place from one array of training coordinates and view masses (known coordinates only);
        a head that is already centred is refused (use HeadBank.fit_centring, which returns re-centred copies)."""
        self.set_centring(*self.centring_sums(coords, weight))
        return self

    def centring_record(self):
        """What the centring was fitted on (receipts; spec §4.3 "Store that mean")."""
        return dict(kind=self.kind, m=int(self.m), centred=bool(self.centred))

    def state_dict(self):
        raise NotImplementedError


class NystromFeatures(Features):
    """Matérn-3/2 Nyström head (spec §4.3): phi(s) = (k(s, Z) - kbar) R^-T with R R^T = k(Z, Z) + jitter I (lower Cholesky),
    kbar the capture/view-weighted training mean of k(s, Z) over known-coordinate observations (so C_known[f] = 0 for
    every U, solver a9), and f(s) = (k(s, Z) - kbar) beta with beta = R^-T U evaluated once per head update; ||U||_F^2 =
    beta^T (K + jitter I) beta is the RKHS ridge up to the jitter (solver a8)."""
    kind = 'nystrom_matern32'

    def __init__(self, Z, length, jitter=JITTER, kbar=None):
        self.Z = Z.to(F64)
        self.length = float(length)
        self.jitter = float(jitter)
        self.m = int(self.Z.shape[0])
        self.K = matern32(dist(self.Z, self.Z), self.length)
        self.R = torch.linalg.cholesky(self.K + self.jitter * torch.eye(self.m, dtype=F64, device=self.Z.device))
        self.kbar = torch.zeros(self.m, dtype=F64, device=self.Z.device) if kbar is None else kbar.to(self.Z.device, F64)
        self.centred = kbar is not None
        self.centring_weight = None

    @property
    def device(self):
        return self.Z.device

    def kernel(self, coords):
        """(k(s, Z) (V, m), known (V,)); rows of missing (non-finite) coordinates are zero."""
        c = coords.to(self.device, F64)
        known = torch.isfinite(c).all(1)
        k = torch.zeros(c.shape[0], self.m, dtype=F64, device=self.device)
        if bool(known.any()):
            k[known] = matern32(dist(c[known], self.Z), self.length)
        return k, known

    def raw(self, coords):
        """k(s, Z) - kbar on known rows, zero on missing rows (unwhitened, centred)."""
        k, known = self.kernel(coords)
        return torch.where(known[:, None], k - self.kbar, torch.zeros_like(k)), known

    def phi(self, coords):
        r, _ = self.raw(coords)
        return torch.linalg.solve_triangular(self.R, r.T, upper=False).T

    def beta(self, U):
        """beta = R^-T U (applied once per head update; spec §4.3)."""
        return torch.linalg.solve_triangular(self.R.T, U.to(F64), upper=True)

    def transform(self, U):
        return self.beta(U)

    def apply(self, coords, t):
        r, _ = self.raw(coords)
        return r @ t

    def centring_sums(self, coords, weight):
        k, known = self.kernel(coords)
        w = weight.to(self.device, F64) * known.to(F64)
        return (w[:, None] * k).sum(0), w.sum()

    def set_centring(self, sum_k, sum_w):
        if self.centred:
            raise ValueError('this head is already centred and may be shared by banks and states: re-centre with '
                             'with_centring / HeadBank.fit_centring (copy-on-write)')
        self.kbar = (sum_k / sum_w).to(self.device, F64)
        self.centring_weight = float(sum_w)
        self.centred = True

    def with_centring(self, sum_k, sum_w):
        f = NystromFeatures.__new__(NystromFeatures)
        f.__dict__.update(self.__dict__)                       # landmarks, kernel and factor are shared, never modified
        f.centred = False
        f.set_centring(sum_k, sum_w)
        return f

    def centring_record(self):
        k = np.ascontiguousarray(self.kbar.detach().to('cpu', F64).numpy())
        return dict(kind=self.kind, m=int(self.m), length=self.length, centred=bool(self.centred),
                    weight_sum=self.centring_weight, kbar_sha256=hashlib.sha256(k.tobytes()).hexdigest())

    def represented(self, coords):
        """||R^-1 k(Z, s)||^2: the share of the prior variance k(s, s) = 1 the landmarks represent (solver I5 rho)."""
        k, known = self.kernel(coords)
        e = (torch.linalg.solve_triangular(self.R, k.T, upper=False) ** 2).sum(0)
        return torch.where(known, e, torch.full_like(e, float('nan')))

    def state_dict(self):
        return dict(kind=self.kind, Z=self.Z.cpu(), length=self.length, jitter=self.jitter, kbar=self.kbar.cpu(),
                    centred=bool(self.centred), centring_weight=self.centring_weight)

    @classmethod
    def from_state_dict(cls, sd, device=None):
        f = cls(sd['Z'].to(device), sd['length'], sd['jitter'], kbar=sd['kbar'].to(device))
        f.centred = bool(sd['centred'])
        f.centring_weight = sd.get('centring_weight')
        return f


def nystrom(Z, length, jitter=JITTER):
    """Nyström Matérn-3/2 features at landmarks Z (spec §4.3); centre with `fit_centring` on the training stream."""
    return NystromFeatures(Z, length, jitter)


def omitted_energy(features, coords):
    """Omitted kernel energy k(s,s) - k(s,Z)(K_ZZ + jitter I)^-1 k(Z,s) = 1 - ||R^-1 k(Z,s)||^2 per location (review §1;
    uncentred form quoted there); NaN where the coordinate is missing."""
    return 1.0 - features.represented(coords)


def omitted_energy_centred(features, coords, ref_coords, ref_weight):
    """Omitted energy of the kernel centred under a reference measure (review §1 'with centering handled consistently'):
    k_c(s,s) - ||psi(s) - psibar||^2 with k_c(s,t) = k(s,t) - m(s) - m(t) + cbar, m(s) = E_ref k(s,u), cbar = E_ref k(u,v),
    psi(s) = R^-1 k(Z,s), psibar = E_ref psi. All means use the same weighted reference sample (a capture-weighted training
    sample), so the value is >= 0 up to roundoff. A diagnostic only: the amended admission rule uses the omitted variance
    before centring (amendment §2.3; geo_local.omitted_variance)."""
    w = ref_weight.to(features.device, F64)
    w = w / w.sum()
    ref = ref_coords.to(features.device, F64)
    kref, _ = features.kernel(ref)
    psi_ref = torch.linalg.solve_triangular(features.R, kref.T, upper=False)          # (m, n_ref)
    psibar = psi_ref @ w
    cbar = w @ matern32(dist(ref, ref), features.length) @ w
    k, known = features.kernel(coords)
    psi = torch.linalg.solve_triangular(features.R, k.T, upper=False)                   # (m, V)
    ms = matern32(dist(coords.to(features.device, F64).nan_to_num(0.0), ref), features.length) @ w
    e = (1.0 - (psi ** 2).sum(0)) - 2.0 * (ms - psibar @ psi) + (cbar - psibar @ psibar)
    return torch.where(known, e, torch.full_like(e, float('nan')))


# ------------------------------------------------------------------------------------------------------------ bank
class HeadBank:
    """Additive GLOBAL geographic heads f(s) = sum_b phi_b(s) U_b (spec §4.3; amendment §2.2: allowed only if they pass the
    numerical checks of the local representation). U is stacked (m, H+Q) with columns [a | q]; the penalty is
    ||U||_F^2 = sum_b ||U_b||_F^2 (lambda_f applied by the criterion). Non-finite coordinates give f = 0 (R55); a batch
    without coordinates is refused. Heads are immutable once centred: banks share them, and re-centring returns a new bank
    of re-centred copies (fit_centring), so no other bank or state moves. A head model of model.State (kind 'bank')."""
    kind = 'bank'

    def __init__(self, heads, width, U=None):
        self.heads = list(heads)
        self.sizes = [int(h.m) for h in self.heads]
        self.offsets = [0]
        for s in self.sizes:
            self.offsets.append(self.offsets[-1] + s)
        self.m = self.offsets[-1]
        dev = self.heads[0].device if self.heads else None
        self.set_U(torch.zeros(self.m, int(width), dtype=F64, device=dev) if U is None else U.to(dev, F64))

    @property
    def width(self):
        return int(self.U.shape[1])

    @property
    def device(self):
        return self.U.device

    def blocks(self, U=None):
        U = self.U if U is None else U
        return [U[a:b] for a, b in zip(self.offsets[:-1], self.offsets[1:])]

    def set_U(self, U):
        """Install head coefficients and evaluate each head's transform once (R^-T U per head update). The transforms are
        held by the bank, never by the shared head objects, so a rejected candidate leaves the kept state intact."""
        self.U = U
        self._t = [h.transform(Ub) for h, Ub in zip(self.heads, self.blocks(U))]
        return self

    def with_U(self, U):
        return HeadBank(self.heads, U.shape[1], U)

    def copy(self):
        """Bank with copied coefficients; the head objects (landmarks, factor, centring) are shared: they are immutable once
        centred (re-centring makes new heads), so sharing them is safe."""
        return HeadBank(self.heads, self.width, self.U.clone())

    def require_centred(self):
        """Refuse (ValueError) a bank with a head whose kernel rows were never centred: spec §4.3 "Center each kernel row by
        its capture/view-weighted training mean ... this fixes f's centering without a free intercept"."""
        bad = [b for b, h in enumerate(self.heads) if not getattr(h, 'centred', False)]
        if bad:
            raise ValueError(f'geographic heads {bad} are not centred on the training stream (spec §4.3); centre the bank '
                             f'with fit_centring / fit_centring_stream')
        return self

    def centring_record(self):
        return [h.centring_record() for h in self.heads]

    def phi(self, coords):
        """(V, m) stacked centred feature rows (zero rows where the coordinate is non-finite; None is refused)."""
        if coords is None:
            raise ValueError('feature rows need the coordinates of the views (R55 applies to non-finite rows only)')
        return fcat([h.phi(coords) for h in self.heads])

    def f(self, coords):
        """(V, H+Q) head prediction through the cached transforms; zero rows for non-finite coordinates (R55). Absent
        coordinates (None) are refused: f = 0 is a per-capture rule, not a batch default."""
        if coords is None:
            raise ValueError('head prediction needs the coordinates of the views (R55 applies to non-finite rows only)')
        out = 0.0
        for h, t in zip(self.heads, self._t):
            out = out + h.apply(coords, t)
        return out

    def penalty(self):
        return (self.U ** 2).sum()

    def fit_centring(self, coords, weight):
        """A new bank whose heads are centred by their capture/view-weighted mean over the known coordinates of one array of
        training coordinates and view masses (spec §4.3); this bank and its heads are unchanged (copy-on-write)."""
        return HeadBank([h.with_centring(*h.centring_sums(coords, weight)) for h in self.heads], self.width, self.U.clone())

    def fit_centring_stream(self, pairs):
        """As fit_centring, from an iterable of (coords, omega) over the training stream (sums in float64)."""
        sums = [None] * len(self.heads)
        for coords, w in pairs:
            for b, h in enumerate(self.heads):
                sk, sw = h.centring_sums(coords, w)
                sums[b] = (sk, sw) if sums[b] is None else (sums[b][0] + sk, sums[b][1] + sw)
        return HeadBank([h.with_centring(sk, sw) for h, (sk, sw) in zip(self.heads, sums)], self.width, self.U.clone())

    def insert_columns(self, at, k):
        """New bank with k zero columns inserted before column `at` (rank extension R60: new a-columns at H; new q-columns
        at the end); predictions are unchanged."""
        z = torch.zeros(self.m, int(k), dtype=F64, device=self.device)
        return self.with_U(torch.cat([self.U[:, :at], z, self.U[:, at:]], 1))

    def rotate_a(self, R, H):
        """U_a -> U_a R for a patch rotation W -> W R (solver a6)."""
        return self.with_U(torch.cat([self.U[:, :H] @ R, self.U[:, H:]], 1))

    def state_dict(self):
        return dict(kind=self.kind, heads=[h.state_dict() for h in self.heads], U=self.U.cpu())

    @classmethod
    def from_state_dict(cls, sd, device=None):
        kinds = {NystromFeatures.kind: NystromFeatures}
        heads = [kinds[h['kind']].from_state_dict(h, device) for h in sd['heads']]
        return cls(heads, sd['U'].shape[1], sd['U'].to(device))


HEAD_LOADERS = {HeadBank.kind: HeadBank.from_state_dict}          # looked up by model.state_from_dict


# ------------------------------------------------------------------------------------------------------------ amended rules
def representation_rule(gen):
    """The geographic representation (amendment §2; PENDING local_geographic_representation): its design values once the
    implementation is certified, the uncertified design in the smoke behind --placeholder-amendments, refusal otherwise."""
    return C.require_amendment('local_geographic_representation', gen)


def geo_weight_rule(gen):
    """The separation of scene shrinkage from geographic evidence (amendment §1; PENDING shrinkage_vs_geographic_weight)."""
    return C.require_amendment('shrinkage_vs_geographic_weight', gen)


def geo_weight(rule, omega, delta):
    """Per-view data weight of the geographic term: exactly omega_i delta_i, delta_i = 1 for a usable recorded coordinate
    (amendment §1.1: "There is no kappa, inverse estimated error, source weight or retained-cell count multiplier in
    it."). Any other rule is refused (NotImplementedError)."""
    if rule.get('geo_weight') != 'omega_delta':
        raise NotImplementedError(f'geographic weight rule {rule.get("geo_weight")!r}: the amended data weight is exactly '
                                  f'omega_i delta_i (amendment §1.1)')
    return omega.to(F64) * delta.to(omega.device, F64)


def shrink_spec(rule):
    """The view-solve shrink that goes with the amended objective: kappa_i = 64/|E_i| ('kappa', model.shrink_of), with or
    without geography (amendment §1.2: theta_i = (M_i + kappa_i Lambda)^-1 h_i, no head prediction in the solve)."""
    if rule.get('kind') != 'geo_predicts_observed_field':
        raise NotImplementedError(f'objective rule {rule.get("kind")!r} is not the amended criterion (amendment §1)')
    return 'kappa'


def global_bank(pool, lengths, width, coords, weight, landmarks=None, start=0, jitter=JITTER):
    """GLOBAL Nyström heads at `lengths` on `landmarks` farthest-point landmarks of a training-only pool (default
    CONTRACT landmarks_start), centred on the training coordinates and view masses (spec §4.3: kernel rows centred by
    their training mean, no free intercept). Not the registered representation: a global head enters a comparison only
    if it passes the numerical checks of the local windows (amendment §2.2; omitted variance on the audit panels,
    geo_local.admission). The receipt records the landmarks and, per head, the centring. Returns (bank, receipt)."""
    if coords is None or weight is None:
        raise ValueError('global_bank needs the training coordinates and view masses to centre the heads (spec §4.3)')
    m = int(C.CONTRACT['landmarks_start']['value'] if landmarks is None else landmarks)
    idx, rad, mind = landmarks_fpt(pool, m, start)
    Z = pool.to(F64)[idx]
    bank = HeadBank([NystromFeatures(Z, l, jitter) for l in lengths], width).fit_centring(coords, weight)
    return bank, dict(kind='global_nystrom', landmark_index=idx.cpu(), covering_radius=rad.cpu(), start=int(start),
                      lengths=list(map(float, lengths)), centring=bank.centring_record())


def build_bank(rule, *args, **kwargs):
    """Head features of the registered representation (rule = representation_rule(gen); kind 'local_nystrom_windows',
    amendment §2.2): built by geo_local.build_heads(rule, ...). Any other kind is refused; the global alternative is
    global_bank, subject to the same numerical checks."""
    if rule.get('kind') != 'local_nystrom_windows':
        raise NotImplementedError(f'representation {rule.get("kind")!r}: the registered representation is '
                                  f'local_nystrom_windows (amendment §2.2)')
    from . import geo_local
    return geo_local.build_heads(rule, *args, **kwargs)

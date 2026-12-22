"""Tiny deterministic synthetic constructions for the engine's known answers (solver 2.8 'Invariants for the single §12
check'), shared by tests/test_model.py, tests/test_geo.py and checks.py.

Every construction is a pure function of its seed. Synthetic values come from numpy PCG64 generators: they define test
data only, never a split, sample or task of the corpus (those use the R51 hashes). Each `ka_*` function measures one known
answer on a device and returns a dict with the measured errors, their tolerances and `ok`; KNOWN_ANSWERS lists them for
checks.py (`run_known_answers(device)`).

These are the known answers of the VISUAL engine (model.py: T + alpha F_visual, the exact view solve, rotations,
diagnostics), as amended on 2026-10-02: the superseded kappa-profiled geographic coupling is gone, and the visual results
are checked to be invariant to supplied coordinates and to a carried head model (amendment §1.2, §6). The known answers of
the geographic term (F_geo, head normal equation, joint W / B updates, local features, output rank, footprint-matched
scores) are in synth_geo.py, with its own KNOWN_ANSWERS and run_known_answers.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §1, §6; "solver" design_notes_20261002/solver_engine_review.md
(2.4 closed forms K1-K5, 2.7 diagnostics, 2.8 invariants); "spec" v2/multilevel_axis_model_design_20261001.md §4, §5, §8,
§12; contract "Verification".
"""
from __future__ import annotations
import math
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import schema
from . import model as M
from . import geo as G

F64 = torch.float64
CELLS = M.CELLS
ORIGIN = (2_560_000.0, 1_190_000.0)        # synthetic LV95 placement (metres)


# ============================================================================================================ batches
def footprints(rng, V, sizes=None, allowed=None):
    """Usable bits for V views: the listed cell counts first (default intact, 1, 2, 3, 7, 63 cells), then random sizes;
    cells drawn without replacement from `allowed` (default all 64; a subset leaves cells unsupported, pi_c = 0)."""
    allowed = np.arange(64) if allowed is None else np.asarray(allowed)
    A = len(allowed)
    sizes = [A, 1, 2, 3, 7, A - 1] if sizes is None else [min(int(n), A) for n in sizes]
    bits = np.zeros(V, np.uint64)
    for i in range(V):
        n = sizes[i] if i < len(sizes) else int(rng.integers(1, A + 1))
        cells = rng.choice(allowed, size=n, replace=False)
        m = np.zeros(64, bool)
        m[cells] = True
        bits[i] = schema.pack_bits(m[None])[0]
    return bits


def make_batch(seed=0, n_captures=10, max_views=4, D=24, density=0.35, unit=True, coords=True, sizes=None,
               missing_coord=None, extent_m=30_000.0, allowed=None):
    """A schema.ViewBatch of n_captures captures with 1..max_views canonical views each, footprints from `footprints`,
    sparse tokens (atom indices unsorted within a token, at least one nonzero), unit L2 values when `unit`, view mass
    omega_i = 1/(P |V_p|), one coordinate per capture (NaN for the capture `missing_coord`)."""
    rng = np.random.default_rng(seed)
    nv = rng.integers(1, max_views + 1, size=n_captures)
    V = int(nv.sum())
    cap = np.repeat(np.arange(n_captures), nv)
    omega = (1.0 / (n_captures * nv))[cap]
    bits = footprints(rng, V, sizes, allowed)
    xy = np.asarray(ORIGIN) + rng.uniform(0, extent_m, size=(n_captures, 2))
    if missing_coord is not None:
        xy[missing_coord] = np.nan
    tok_view, tok_cell, idx, val, indptr = [], [], [], [], [0]
    for i in range(V):
        for c in np.flatnonzero(schema.unpack_bits(bits[i:i + 1])[0]):
            k = max(1, int(rng.binomial(D, density)))
            a = rng.choice(D, size=k, replace=False)
            v = rng.normal(size=k)
            if unit:
                v = v / np.linalg.norm(v)
            tok_view.append(i)
            tok_cell.append(c)
            idx.append(a)
            val.append(v)
            indptr.append(indptr[-1] + k)
    b = schema.ViewBatch(rows=np.arange(V, dtype=np.int64), capture=cap.astype(np.int64), omega=omega,
                         n_cells=schema.popcount64(bits).astype(np.int16), bits=bits,
                         tok_view=np.asarray(tok_view, np.int32), tok_cell=np.asarray(tok_cell, np.int8),
                         indptr=np.asarray(indptr, np.int64), idx=np.concatenate(idx).astype(np.int32),
                         val=np.concatenate(val).astype(np.float32), coords=(xy[cap] if coords else None), dim=D)
    b.check()
    return b


def batch_from_dense(X, bits, omega, coords=None):
    """ViewBatch from dense per-cell values X (V, 64, D): only usable cells enter (bits), with their nonzero atoms.
    Values at masked cells are never read (masked cells are absent, not zero-valued observations; spec §3)."""
    V, _, D = X.shape
    tok_view, tok_cell, idx, val, indptr = [], [], [], [], [0]
    for i in range(V):
        for c in np.flatnonzero(schema.unpack_bits(np.asarray(bits[i:i + 1], np.uint64))[0]):
            a = np.flatnonzero(X[i, c] != 0)
            tok_view.append(i)
            tok_cell.append(c)
            idx.append(a)
            val.append(X[i, c, a])
            indptr.append(indptr[-1] + len(a))
    bits = np.asarray(bits, np.uint64)
    b = schema.ViewBatch(rows=np.arange(V, dtype=np.int64), capture=np.arange(V, dtype=np.int64), omega=np.asarray(omega, float),
                         n_cells=schema.popcount64(bits).astype(np.int16), bits=bits, tok_view=np.asarray(tok_view, np.int32),
                         tok_cell=np.asarray(tok_cell, np.int8), indptr=np.asarray(indptr, np.int64),
                         idx=np.concatenate(idx).astype(np.int32), val=np.concatenate(val).astype(np.float32),
                         coords=coords, dim=D)
    b.check()
    return b


def split(batch, parts):
    """Contiguous view ranges of a batch as separate ViewBatches (multi-batch passes, resume)."""
    cuts = np.linspace(0, batch.n_views, parts + 1).astype(int)
    out = []
    tok_lo = np.searchsorted(batch.tok_view, cuts, side='left')
    for p in range(parts):
        v0, v1, t0, t1 = cuts[p], cuts[p + 1], tok_lo[p], tok_lo[p + 1]
        a, b_ = batch.indptr[t0], batch.indptr[t1]
        out.append(schema.ViewBatch(rows=batch.rows[v0:v1], capture=batch.capture[v0:v1], omega=batch.omega[v0:v1],
                                    n_cells=batch.n_cells[v0:v1], bits=batch.bits[v0:v1],
                                    tok_view=(batch.tok_view[t0:t1] - v0).astype(np.int32), tok_cell=batch.tok_cell[t0:t1],
                                    indptr=batch.indptr[t0:t1 + 1] - a, idx=batch.idx[a:b_], val=batch.val[a:b_],
                                    coords=None if batch.coords is None else batch.coords[v0:v1], dim=batch.dim))
    return out


def permute_tokens(batch, seed, with_positions=True):
    """Within-view token permutation. with_positions=True moves each token with its cell (a pure reordering); False keeps
    the cell sequence and moves the values, i.e. reassigns positions inside each view (the arrangement control)."""
    rng = np.random.default_rng(seed)
    order, cells = [], batch.tok_cell.copy()
    for i in range(batch.n_views):
        t = np.flatnonzero(batch.tok_view == i)
        p = rng.permutation(t)
        order.append(p)
        if not with_positions:
            cells[t] = batch.tok_cell[t]
    order = np.concatenate(order)
    lens = np.diff(batch.indptr)[order]
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.concatenate([batch.idx[batch.indptr[t]:batch.indptr[t + 1]] for t in order])
    val = np.concatenate([batch.val[batch.indptr[t]:batch.indptr[t + 1]] for t in order])
    tok_cell = batch.tok_cell[order] if with_positions else cells
    out = schema.ViewBatch(rows=batch.rows, capture=batch.capture, omega=batch.omega, n_cells=batch.n_cells, bits=batch.bits,
                           tok_view=batch.tok_view[order], tok_cell=tok_cell.astype(np.int8), indptr=indptr, idx=idx, val=val,
                           coords=batch.coords, dim=batch.dim)
    out.check()
    return out


# ============================================================================================================ states
def random_orthonormal(D, H, seed, device=None):
    g = torch.Generator().manual_seed(int(seed))
    return torch.linalg.qr(torch.randn(D, H, generator=g, dtype=F64))[0].to(device)


def random_fields(pi, H, Q, seed, B_old=None):
    """Q constrained configuration fields (centred, pi-whitened) from Gaussian candidates (spec §4.1)."""
    g = torch.Generator().manual_seed(int(seed))
    F = torch.randn(CELLS, H, Q + 4, generator=g, dtype=F64).to(pi.device)
    B, rec = M.constrain_fields(F, pi, B_old)
    return B[:, :, :Q]


def make_state(batches, H=5, Q=2, pen=None, seed=1, heads=None, device=None):
    """State on the stream `batches`: moments by token_moments, random orthonormal W, random constrained B."""
    D = batches[0].dim
    pi, mu_c, mu = M.token_moments(batches, D, device)
    pen = pen or M.Penalties(alpha=0.5, lambda_a=0.05, lambda_q=0.1, lambda_B=0.01, lambda_f=0.1)
    B = random_fields(pi, H, Q, seed + 1) if Q else torch.zeros(CELLS, H, 0, dtype=F64, device=device)
    return M.State(random_orthonormal(D, H, seed, device), B, mu_c, mu, pi, pen, heads)


def make_bank(batches, width, m=6, lengths=(4_000.0, 15_000.0), seed=3, scale=0.3, device=None):
    """Nyström heads at `lengths` on m farthest-point landmarks of the unique capture coordinates, centred on the stream's
    known coordinates with the view masses, random coefficients (spec §4.3)."""
    xy = np.concatenate([b.coords for b in batches])
    w = np.concatenate([b.omega for b in batches])
    pool = np.unique(xy[np.isfinite(xy).all(1)], axis=0)
    idx, _, _ = G.landmarks_fpt(torch.as_tensor(pool, dtype=F64, device=device), m, start=0)
    Z = torch.as_tensor(pool, dtype=F64, device=device)[idx]
    bank = G.HeadBank([G.NystromFeatures(Z, l) for l in lengths], width)
    bank = bank.fit_centring(torch.as_tensor(xy, dtype=F64, device=device), torch.as_tensor(w, dtype=F64, device=device))
    g = torch.Generator().manual_seed(int(seed))
    return bank.with_U(scale * torch.randn(bank.m, width, generator=g, dtype=F64).to(device))


def planted(seed=7, D=30, H=4, Q=2, V=60, noise=0.0, device=None):
    """Planted configuration (K5): intact views, x_ic = mu_c + W0 (a_i + B0_c q_i), a and q centred under the view masses so
    the stream's mu_c equals the planted one; noise-free unless `noise`."""
    rng = np.random.default_rng(seed)
    pi = torch.full((CELLS,), 1.0 / CELLS, dtype=F64)
    W0 = random_orthonormal(D, H, seed + 1)
    B0 = random_fields(pi, H, Q, seed + 2)
    om = np.full(V, 1.0 / V)
    a = rng.normal(size=(V, H)) * np.linspace(2.0, 1.0, H)
    q = rng.normal(size=(V, Q)) * np.linspace(1.5, 1.0, Q)
    a -= om @ a
    q -= om @ q
    mu0 = 0.2 * rng.normal(size=(CELLS, D))
    y = a[:, None, :] + np.einsum('chq,vq->vch', B0.numpy(), q)
    X = mu0[None] + np.einsum('dh,vch->vcd', W0.numpy(), y)
    if noise:
        X = X + noise * rng.normal(size=X.shape)
    X[X == 0] = 1e-12
    bits = np.full(V, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
    b = batch_from_dense(X.astype(np.float32), bits, om)
    return b, dict(W0=W0.to(device), B0=B0.to(device), mu0=torch.as_tensor(mu0, device=device), a=a, q=q)


def sentinel_split(seed=11, D=20):
    """Leakage construction: a fit stream and a co-located selection stream whose tokens alone carry the sentinel atom D-1."""
    fit = make_batch(seed, n_captures=8, D=D - 1)
    fit = schema.ViewBatch(**{**fit.__dict__, 'dim': D})
    sel = make_batch(seed + 1, n_captures=4, D=D)
    k = min(sel.n_views, fit.n_views)
    sel.coords[:k] = fit.coords[:k]                       # co-located with fit captures
    sel.val[sel.idx == D - 1] = 0.9
    return fit, sel


# ============================================================================================================ helpers
def _dev(device):
    return torch.device(device)


def _bitwise(dev):
    """0 on CPU (sequential index_add: repeated runs are bit-identical); roundoff on CUDA, where index_add uses atomics."""
    return 0.0 if dev.type == 'cpu' else 1e-12


def _res(**kw):
    ok = all(kw[k] <= kw['tol_' + k] for k in list(kw) if not k.startswith('tol_') and 'tol_' + k in kw)
    return dict(kw, ok=bool(ok))


def _maxabs(a, b):
    """max |a - b| on the host (operands may sit on different devices)."""
    return float((torch.as_tensor(a).to('cpu', F64) - torch.as_tensor(b).to('cpu', F64)).abs().max())


def principal_cos(A, B):
    """Cosines of the principal angles between the column spans of A and B."""
    qa = torch.linalg.qr(A)[0]
    qb = torch.linalg.qr(B)[0]
    return torch.linalg.svdvals(qa.T @ qb)


# ============================================================================================================ known answers
def ka_sparse_dense_loss(device='cpu'):
    """Sparse-identity token loss equals the dense norm, for an orthonormal and a non-orthonormal W, including tokens whose
    support misses most of the prediction's mass (solver 2.8 'Sparse versus dense loss')."""
    dev = _dev(device)
    b = make_batch(1, D=40, density=0.1)
    tb = M.as_torch(b, dev)
    g = torch.Generator().manual_seed(5)
    mu_c = torch.randn(CELLS, 40, generator=g, dtype=F64).to(dev) * 0.3
    X = M.dense_tokens(tb, 40) - mu_c[tb.tok_cell]
    errs = []
    for W in (random_orthonormal(40, 6, 2, dev), torch.randn(40, 6, generator=g, dtype=F64).to(dev)):
        z = torch.randn(tb.T, 6, generator=g, dtype=F64).to(dev)
        dense = ((X - z @ W.T) ** 2).sum(1)
        sparse = M.token_sq_error(tb, mu_c, W, z, WtW=W.T @ W)
        errs.append(_maxabs(dense, sparse))
    W = random_orthonormal(40, 6, 2, dev)
    z = torch.randn(tb.T, 6, generator=g, dtype=F64).to(dev)
    errs.append(_maxabs(((X - z @ W.T) ** 2).sum(1), M.token_sq_error(tb, mu_c, W, z)))
    return _res(err=max(errs), tol_err=1e-10)


def ka_support_normalisation(device='cpu', lambda_a=0.03):
    """A view with 3 of 64 cells: token weight omega/3, shrink kappa = 64/3, and at Q = 0 the exact answer
    a = ybar / (1 + kappa lambda_a) (solver 2.8 'Retained-support normalisation')."""
    dev = _dev(device)
    b = make_batch(2, sizes=[3, 64, 5, 1])
    tb = M.as_torch(b, dev)
    st = make_state([b], H=5, Q=0, pen=M.Penalties(0.0, lambda_a, 0.0, 0.0, 0.0), device=dev)
    i = 0
    w = (tb.omega / tb.n_cells)[tb.tok_view]
    err_w = _maxabs(w[tb.tok_view == i], torch.full((3,), float(tb.omega[i]) / 3.0, dtype=F64))
    kappa = M.shrink_of('kappa', tb)
    err_k = abs(float(kappa[i]) - 64.0 / 3.0)
    y = (M.dense_tokens(tb, st.D) - st.mu_c[tb.tok_cell]) @ st.W
    ybar = y[tb.tok_view == i].mean(0)
    th = M.view_solve(tb, st, 'kappa', None, F64)
    err_a = _maxabs(th[i], ybar / (1.0 + (64.0 / 3.0) * lambda_a))
    return _res(err_w=err_w, tol_err_w=1e-15, err_k=err_k, tol_err_k=1e-12, err_a=err_a, tol_err_a=1e-12)


def ka_token_order(device='cpu'):
    """Permuting tokens with their cells leaves theta and J unchanged; reassigning positions changes theta when Q > 0
    (solver 2.8 'Token order with positions'). Atom order inside tokens is already unsorted by construction."""
    dev = _dev(device)
    b = make_batch(3)
    st = make_state([b], H=5, Q=2, device=dev)
    th0 = M.view_solve(b, st, 'kappa', None, F64)
    th1 = M.view_solve(permute_tokens(b, 9, True), st, 'kappa', None, F64)
    th2 = M.view_solve(permute_tokens(b, 9, False), st, 'kappa', None, F64)
    J0 = M.objective_direct([b], st, 'kappa')['total']
    J1 = M.objective_direct([permute_tokens(b, 9, True)], st, 'kappa')['total']
    moved = _maxabs(th0[:, 5:], th2[:, 5:])
    r = _res(err_theta=_maxabs(th0, th1), tol_err_theta=1e-12, err_J=abs(float(J0 - J1)), tol_err_J=1e-12)
    r['moved_without_positions'] = moved
    r['ok'] = r['ok'] and moved > 1e-6
    return r


def ka_masked_cells(device='cpu'):
    """Arbitrary values in masked cells leave the statistics bit-identical; retaining one more cell changes them
    (solver 2.8 'Masked-cell invariance'). batch_from_dense never reads masked cells, so the engine's own guard is tested
    as well: a token relabelled to a masked cell of its view (bits unchanged; ViewBatch.check counts only) is refused."""
    dev = _dev(device)
    rng = np.random.default_rng(4)
    V, D = 12, 16
    X = rng.normal(size=(V, CELLS, D)).astype(np.float32)
    bits = footprints(rng, V, [64, 1, 2, 3, 40, 20])
    um = schema.unpack_bits(bits)
    X2 = X.copy()
    X2[~um] = rng.normal(size=(int((~um).sum()), D)).astype(np.float32) * 50.0
    om = np.full(V, 1.0 / V)
    b1, b2 = batch_from_dense(X, bits, om), batch_from_dense(X2, bits, om)
    st = make_state([b1], H=4, Q=2, device=dev)
    s1 = M.pass_stats([b1], st, dense_data=True, gemm=F64)
    s2 = M.pass_stats([b2], st, dense_data=True, gemm=F64)
    same = max(float((getattr(s1, k) - getattr(s2, k)).abs().max()) for k in ('dT', 'Qc', 'Qt', 'sq'))
    bits3 = bits.copy()
    c = int(np.flatnonzero(~um[1])[0])
    bits3[1] = bits3[1] | np.uint64(1 << c)
    s3 = M.pass_stats([batch_from_dense(X2, bits3, om)], st, dense_data=True, gemm=F64)
    changed = float((s1.dT - s3.dT).abs().max())
    i = 1                                                   # view 1 has one usable cell: move its token to a masked cell
    t = int(np.flatnonzero(b1.tok_view == i)[0])
    tc = b1.tok_cell.copy()
    tc[t] = int(np.flatnonzero(~um[i])[0])
    bad = schema.ViewBatch(**{**b1.__dict__, 'tok_cell': tc})
    refused = False
    try:
        M.view_solve(bad, st, 'kappa', None, F64)
    except ValueError:
        refused = True
    try:
        schema_passes = bool(bad.check())                   # schema.ViewBatch.check compares counts only (today)
    except AssertionError:
        schema_passes = False
    r = _res(err_masked=same, tol_err_masked=_bitwise(dev))
    r.update(changed_when_retained=changed, masked_token_refused=refused, masked_token_passes_viewbatch_check=schema_passes)
    r['ok'] = r['ok'] and changed > 1e-8 and refused
    return r


def ka_schur_dense(device='cpu'):
    """Schur block solve equals the dense normal equations on random masks including n = 1, with and without a geographic
    prediction; the field inner product sum_c pi_c A_c^T W^T W A_c = I (solver a4, a5; 2.8 'Schur versus dense')."""
    dev = _dev(device)
    b = make_batch(5, n_captures=14, sizes=[1, 1, 2, 64, 3, 9, 1])
    st = make_state([b], H=6, Q=3, device=dev)
    tb = M.as_torch(b, dev)
    g = torch.Generator().manual_seed(3)
    f = torch.randn(tb.V, 9, generator=g, dtype=F64).to(dev)
    e1 = _maxabs(M.view_solve(b, st, 'kappa', None, F64), M.view_solve_dense(b, st, 'kappa', None))
    e2 = _maxabs(M.view_solve(b, st, 'kappa', f, F64), M.view_solve_dense(b, st, 'kappa', f))
    e3 = _maxabs(M.view_solve(b, st, 0.7, f, F64, route='pooled'), M.view_solve_dense(b, st, 0.7, f))
    A = M._A_cells(st.B, st.H)
    Gf = torch.einsum('c,chj,dh,de,cek->jk', st.pi, A, st.W, st.W, A)
    eG = _maxabs(Gf, torch.eye(9, dtype=F64))
    return _res(err_schur=max(e1, e2, e3), tol_err_schur=1e-10, err_Gfield=eG, tol_err_Gfield=1e-12)


def ka_fast_gemm(device='cpu'):
    """The default float32 batch-GEMM path agrees with the float64 path to float32 accuracy (NUMERICS token_dtype)."""
    dev = _dev(device)
    b = make_batch(6, n_captures=12)
    st = make_state([b], H=6, Q=2, device=dev)
    e = _maxabs(M.view_solve(b, st, 'kappa', None, torch.float32), M.view_solve(b, st, 'kappa', None, F64))
    return _res(err=e, tol_err=1e-4)


def _setup(dev, Q=2, alpha=0.5, missing=None, n_parts=2, seed=8, heads=False):
    """A 16-capture stream split in parts and a state on it (H = 5); with `heads`, the state carries a centred Nystrom head
    bank with random coefficients (a head model in the sense of model.State; the visual engine never reads it)."""
    b = make_batch(seed, n_captures=16, missing_coord=missing)
    st = make_state([b], H=5, Q=Q, pen=M.Penalties(alpha, 0.05, 0.1, 0.02, 0.1), device=dev)
    if heads:
        st = replace(st, heads=make_bank([b], st.H + st.Q, device=dev))
    return b, split(b, n_parts), st


def _geo_setup(dev, Q=2, alpha=0.5, missing=None, n_parts=2, seed=8):
    """_setup with a carried head model (beta = 0): every visual result must equal the one without it."""
    return _setup(dev, Q, alpha, missing, n_parts, seed, heads=True)


def ka_statistics_identity(device='cpu'):
    """Visual criterion: J(Set B) = J(Set A) = direct token-level J at the pass point, the N identity N = S_b W + sum_c
    dT_c B_c^T, the pass-point term accumulation, and Set B = direct J at an arbitrary (W, B) with q fixed and a re-profiled
    (solver 2.1, 2.8 'Statistics identity'). The state carries a head model and one coordinate is missing: with beta = 0
    neither changes any value (amendment §1.1 "beta = 0 is no geography")."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, missing=3)
    stats = M.pass_stats(parts, st, dense_data=True, gemm=F64)
    JB = M.objective(stats, st)
    JD = M.objective_direct(parts, st, 'kappa', f=None)
    JH = M.objective_direct(parts, st, 'kappa')                     # head model read, beta = 0: the same J
    thetas = [M.view_solve(p, st, 'kappa', None, F64) for p in parts]
    sA = M.setA_stats(parts, st, theta=thetas, fixed=M.Fixed(stats.S, stats.trS, stats.Sb))
    JA = M.objective_setA(sA, st)
    pt = M.pass_terms(stats, st)
    N_B = stats.Sb.mm(st.W) + torch.einsum('cdq,chq->dh', stats.dT, st.B)
    eN = _maxabs(M.setA_N(sA, st), N_B)
    # arbitrary state, q fixed at the pass solution, a re-profiled
    W2 = random_orthonormal(st.D, st.H, 77, dev)
    B2 = random_fields(st.pi, st.H, st.Q, 78)
    st2 = replace(st, W=W2, B=B2)
    qs = [t[:, st.H:] for t in thetas]
    JB2 = M.objective(stats, st2)['total']
    JD2 = M.objective_direct(parts, st2, 'kappa', f=None, q=qs)['total']
    scale = max(1.0, abs(float(JD['total'])))
    return _res(err_BA=abs(float(JB['total'] - JA['total'])) / scale, tol_err_BA=1e-11,
                err_BD=abs(float(JB['total'] - JD['total'])) / scale, tol_err_BD=1e-11,
                err_F=abs(float(JB['F'] - JD['F'])) / scale, tol_err_F=1e-11,
                err_terms=abs(float(pt['F'] - JB['F'])) / scale, tol_err_terms=1e-11,
                err_trS=abs(float(stats.terms['trS_tokens'] - stats.trS)) / scale, tol_err_trS=1e-11,
                err_beta0=abs(float(JH['total'] - JD['total'])), tol_err_beta0=_bitwise(dev),
                err_N=eN, tol_err_N=1e-11, err_arbitrary=abs(float(JB2 - JD2)) / scale, tol_err_arbitrary=1e-11)


def ka_monotonicity(device='cpu', passes=20):
    """20 complete passes of the visual criterion with Q > 0 and alpha > 0 (a head model carried, untouched): no accepted
    step raises J, the pass-level J never exceeds the last inner value, constraints hold to 1e-12, and a deliberately bad
    proposal is rejected (R25; solver 2.8)."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, alpha=0.5)
    fixed = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    st, log, tr = M.run_passes(parts, st, fixed=fixed, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=passes),
                               b_iters=3, gemm=F64)
    rises = [r['after'] - r['before'] for r in log if r['block'] != 'pass' and r.get('accepted')]
    pass_rise = [r['rise'] for r in log if r['block'] == 'pass' and r['rise'] is not None]
    cr = M.constraint_residuals(st)
    stats = M.pass_stats(parts, st, fixed=fixed, gemm=F64)
    bad = replace(st, W=random_orthonormal(st.D, st.H, 99, dev))
    _, ok_bad, j0, j1 = M.try_step(st, bad, stats, 'W')
    r = _res(max_accepted_rise=max(rises + [0.0]), tol_max_accepted_rise=0.0,
             max_pass_rise=max(pass_rise + [0.0]), tol_max_pass_rise=1e-12,
             orthonormality=cr['orthonormality'], tol_orthonormality=1e-12, centring=cr['centring'], tol_centring=1e-12,
             whitening=cr['whitening'], tol_whitening=1e-12)
    r.update(bad_step_accepted=bool(ok_bad), bad_step_rise=j1 - j0, passes=len(tr.trace), J_first=tr.trace[0],
             J_last=tr.trace[-1], accepted_steps=sum(bool(x.get('accepted')) for x in log))
    r['ok'] = r['ok'] and not ok_bad and j1 > j0 and tr.trace[-1] < tr.trace[0]
    return r


def ka_closed_forms(device='cpu'):
    """K1 (Q = 0, alpha in {0, 0.5, 1}): direct J at W* equals J* and the engine from a random start reaches J*; K4: at
    alpha = 1 and fixed theta, polar(N) attains 2 tr(W^T N) = 2 ||N||_* (solver 2.4). The geographic Q = 0 eigenproblem of
    the superseded coupling (K2) no longer applies (amendment §1.2); the closed form of the amended joint criterion is a
    known answer of synth_geo.py."""
    dev = _dev(device)
    out = {}
    b = make_batch(12, n_captures=16)
    for alpha in (0.0, 0.5, 1.0):
        st = make_state([b], H=4, Q=0, pen=M.Penalties(alpha, 0.05, 0.0, 0.0, 0.0), device=dev)
        fx = M.fixed_dense([b], st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
        Ws, Js, ev = M.closed_form_q0(fx.S, fx.Sb, alpha, st.H)
        Jd = M.objective_direct([b], replace(st, W=Ws), 'kappa')['total']
        stats = M.pass_stats([b], st, fixed=fx, gemm=F64)
        cur = st
        for _ in range(400):
            cur, _, _, _ = M.update_W(cur, stats)
        Je = M.objective(stats, cur)['total']
        out[f'K1_alpha{alpha}_direct'] = abs(float(Jd - Js))
        out[f'K1_alpha{alpha}_engine'] = abs(float(Je - Js)) / max(1e-12, float(Js))
    # K4
    st = make_state([b], H=4, Q=2, pen=M.Penalties(1.0, 0.05, 0.1, 0.0, 0.0), device=dev)
    sA = M.setA_stats([b], st, fixed=M.fixed_dense([b], st.mu_c))
    N = M.setA_N(sA, st)
    Wp = M.polar_setA(sA, st)
    out['K4_nuclear'] = abs(float(2.0 * (Wp * N).sum() - 2.0 * torch.linalg.svdvals(N).sum()))
    tol = dict(K1_alpha0_0_direct=1e-11, K1_alpha0_5_direct=1e-11, K1_alpha1_0_direct=1e-11, K4_nuclear=1e-11)
    errs = {k.replace('.', '_'): v for k, v in out.items()}
    ok = all(v <= (tol.get(k, 1e-8)) for k, v in errs.items())
    return dict(errs, ok=bool(ok))


def ka_planted(device='cpu'):
    """K5: intact noise-free planted configuration with ridges near zero. The PCA basis spans W0, residual position-field
    PCA (init_B) recovers the planted field span, the scene residual vanishes, and from a perturbed start the passes drive
    the residual down while the span converges (solver 2.4 K5, 2.5)."""
    dev = _dev(device)
    b, tr = planted(device=dev)
    D, H, Q = 30, 4, 2
    pen = M.Penalties(0.0, 1e-10, 1e-10, 0.0, 0.0)
    pi, mu_c, mu = M.token_moments([b], D, dev)
    fx = M.fixed_dense([b], mu_c, 'kappa', pen.lambda_a, gemm=F64)
    Ws, _, ev = M.closed_form_q0(fx.S, fx.Sb, 0.0, H)
    span_W = float(principal_cos(Ws, tr['W0']).min())
    st = M.State(Ws, torch.zeros(CELLS, H, 0, dtype=F64, device=dev), mu_c, mu, pi, pen)
    st, rec = M.init_B([b], st, 'kappa', Q, seed=3, iters=60, tol=1e-12, gemm=F64)
    field = lambda s: torch.einsum('dh,chq->cdq', s.W, s.B).reshape(-1, Q)
    span_B = float(principal_cos(field(st), torch.einsum('dh,chq->cdq', tr['W0'], tr['B0']).reshape(-1, Q)).min())
    o = M.objective_direct([b], st, 'kappa')
    rel_res = float(o['scene'] / fx.trS)
    # perturbed start, MM passes (residuals measured directly on tokens)
    pert = replace(st, B=M.constrain_fields(st.B + 0.3 * random_fields(st.pi, H, Q, 21), st.pi)[0][:, :, :Q])
    res0 = float(M.objective_direct([b], pert, 'kappa')['scene'])
    pert, log, trk = M.run_passes([b], pert, fixed=fx, tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=30),
                                  b_iters=20, update_basis=False, gemm=F64)
    res1 = float(M.objective_direct([b], pert, 'kappa')['scene'])
    span_B2 = float(principal_cos(field(pert), torch.einsum('dh,chq->cdq', tr['W0'], tr['B0']).reshape(-1, Q)).min())
    r = _res(one_minus_cos_W=1.0 - span_W, tol_one_minus_cos_W=1e-10, one_minus_cos_B=1.0 - span_B,
             tol_one_minus_cos_B=1e-8, rel_residual=rel_res, tol_rel_residual=1e-8)
    r.update(init=rec, perturbed_residual_start=res0, perturbed_residual_end=res1, one_minus_cos_B_after_passes=1.0 - span_B2)
    r['ok'] = r['ok'] and res1 < 1e-8 * res0 and 1.0 - span_B2 < 1e-8
    return r


def ka_mask_diagnostics(device='cpu'):
    """Mask-only diagnostics equal the dense computation (condition number, rank, leverage, per-axis leverage, observed
    energy, reference-support share, unidentified part), for coordinate axes and a rotation V, and sum_j leverage_j equals
    the trace (solver 2.7)."""
    dev = _dev(device)
    b = make_batch(13, n_captures=14, sizes=[1, 2, 3, 64, 5, 1, 4])
    st = make_state([b], H=5, Q=3, device=dev)
    tb = M.as_torch(b, dev)
    g = torch.Generator().manual_seed(4)
    Vr = torch.linalg.qr(torch.randn(8, 8, generator=g, dtype=F64))[0].to(dev)
    errs = {}
    for name, V in (('identity', None), ('rotation', Vr)):
        d = M.mask_diagnostics(tb.bits, st, 'kappa', V)
        ref = dense_diagnostics(tb.bits, st, 'kappa', V)
        for k in ('cond', 'leverage', 'axis_leverage', 'energy', 'ref_share', 'unidentified'):
            errs[f'{name}_{k}'] = _maxabs(d[k], ref[k]) / max(1.0, float(ref[k].abs().max()))
        errs[f'{name}_rank'] = float((d['rank'] - ref['rank']).abs().max())
        errs[f'{name}_sum'] = _maxabs(d['axis_leverage'].sum(1), d['leverage'])
    ok = all(v <= 1e-9 for v in errs.values())
    return dict(errs, ok=bool(ok))


def dense_diagnostics(bits, state, shrink, V=None, tol=1e-9):
    """Dense reference of mask_diagnostics: M_i = mean_E A_c^T A_c and (M_i + s Lambda) formed explicitly."""
    dev = state.device
    mask = M.bits_to_mask(bits, dev)
    n = mask.sum(1)
    s = M.KAPPA / n if shrink == 'kappa' else torch.full_like(n, float(shrink))
    H, Q = state.H, state.Q
    K = H + Q
    Vr = torch.eye(K, dtype=F64, device=dev) if V is None else V
    Mm = M._dense_M(mask, state)
    lam = state.pen.lam(H, Q, dev)
    Mk = Mm + torch.diag_embed(s[:, None] * lam)
    ev = torch.linalg.eigvalsh(Mk)
    X = torch.linalg.solve(Mk, Mm)
    A = M._A_cells(state.B, H)
    fields = torch.einsum('chk,kj->chj', A, Vr)
    eps = (fields ** 2).sum(1)
    out = dict(cond=ev[:, -1] / ev[:, 0], leverage=torch.diagonal(X, dim1=1, dim2=2).sum(1),
               axis_leverage=torch.einsum('kj,vkl,lj->vj', Vr, X, Vr), energy=torch.einsum('kj,vkl,lj->vj', Vr, Mm, Vr),
               ref_share=mask @ (state.pi[:, None] * eps))
    mev, mU = torch.linalg.eigh(Mm)
    thr = tol * torch.linalg.eigvalsh(Mm)[:, -1].clamp(min=1.0)
    null = mev <= thr[:, None]
    out['rank'] = (~null).sum(1)
    Un = mU * null[:, None, :].to(F64)
    out['unidentified'] = ((Un.transpose(1, 2) @ Vr[None]) ** 2).sum(1)
    return out


def ka_rotations(device='cpu'):
    """Patch rotation (W^T S W eigenbasis): J unchanged, reconstructions W A_c theta unchanged, cov(y) diagonal and descending,
    view solves equivariant (the visual solve and the fusion product), a carried head model rotated with W so that its
    predicted field W A_c f is unchanged; scene rotation: cov(z) = diag(d), theta = m + V z reproduces W A_c theta, sign
    rule applied (spec §8; solver a6, a7)."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, missing=None)
    fixed = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    stats = M.pass_stats(parts, st, fixed=fixed, gemm=F64)
    R, e = M.patch_rotation(st.W, fixed.S)
    st2 = M.rotate_patch(st, R)
    eJ = abs(float(M.objective(stats, st)['total'] - M.objective(stats, st2)['total']))
    cov = st2.W.T @ fixed.S.mm(st2.W)
    eCov = _maxabs(cov, torch.diag(e))
    tb = M.as_torch(b, dev)
    f1, f2 = M.f_of(tb, st), M.f_of(tb, st2)
    rec = lambda s, th: torch.einsum('dh,chk,vk->vcd', s.W, M._A_cells(s.B, s.H), th)
    eField = _maxabs(rec(st, f1), rec(st2, f2))
    eEq = 0.0
    for fa, fb in ((None, None), (f1, f2)):
        th1 = M.view_solve(tb, st, 'kappa', fa, F64)
        th2 = M.view_solve(tb, st2, 'kappa', fb, F64)
        eEq = max(eEq, _maxabs(M.rotate_theta_patch(th1, R), th2))
    eRec = _maxabs(rec(st, th1), rec(st2, th2))
    sgn = M.sign_fix(st2.W)[1]
    # scene rotation on visual-only theta
    th0 = M.view_solve(tb, st2, 'kappa', None, F64)
    V, d, m = M.scene_rotation(th0, tb.omega, st2)
    z = M.scene_scores(th0, V, m)
    w = tb.omega / tb.omega.sum()
    cz = z.T @ (w[:, None] * z)
    eZ = _maxabs(cz, torch.diag(d))
    eBack = _maxabs(rec(st2, m + z @ V.T), rec(st2, th0))
    F = M.axis_fields(st2, V)
    flat = F.permute(2, 0, 1).reshape(V.shape[1], -1)
    sign_ok = bool((flat[torch.arange(V.shape[1]), flat.abs().argmax(1)] > 0).all())
    r = _res(err_J=eJ, tol_err_J=1e-11, err_cov_y=eCov, tol_err_cov_y=1e-11, err_equivariance=eEq, tol_err_equivariance=1e-10,
             err_reconstruction=eRec, tol_err_reconstruction=1e-10, err_cov_z=eZ, tol_err_cov_z=1e-11,
             err_back=eBack, tol_err_back=1e-10, err_head_field=eField, tol_err_head_field=1e-10)
    r['patch_sign_ok'] = bool((sgn > 0).all())
    r['scene_sign_ok'] = sign_ok
    r['descending'] = bool((e[:-1] >= e[1:]).all() and (d[:-1] >= d[1:]).all())
    r['ok'] = r['ok'] and r['patch_sign_ok'] and sign_ok and r['descending']
    return r


def ka_rank_extension(device='cpu'):
    """Rank extension (R60): appended leading eigenvectors of P_perp S P_perp keep W orthonormal and the constraints; at
    fixed theta J drops by exactly (1 - alpha) tr(W_new^T S W_new); re-profiled, J does not rise; a carried head model gains
    zero a-columns, so its prediction is unchanged (solver 2.5)."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, alpha=0.25)
    J0 = M.objective_direct(parts, st, 'kappa')
    thetas = [M.view_solve(p, st, 'kappa', None, F64) for p in parts]
    fx = M.fixed_dense(parts, st.mu_c)
    st2, rec = M.extend_rank(fx.S, st.W, 3, st.pen.alpha, state=st)
    k = st2.H - st.H
    padk = lambda t: torch.cat([t[:, :st.H], torch.zeros(t.shape[0], k, dtype=F64, device=dev), t[:, st.H:]], 1)
    J_fixed = M.objective_direct(parts, st2, 'kappa', theta=[padk(t) for t in thetas])
    Wn = st2.W[:, st.H:]
    drop = (1.0 - st.pen.alpha) * float((Wn * fx.S.mm(Wn)).sum())
    J1 = M.objective_direct(parts, st2, 'kappa')
    cr = M.constraint_residuals(st2)
    tb = M.as_torch(b, dev)
    eHead = _maxabs(padk(M.f_of(tb, st)), M.f_of(tb, st2))
    return _res(err_drop=abs(float(J0['total'] - J_fixed['total']) - drop), tol_err_drop=1e-11,
                rise=float(J1['total'] - J0['total']), tol_rise=0.0, orthonormality=cr['orthonormality'],
                tol_orthonormality=1e-12, whitening=cr['whitening'], tol_whitening=1e-12,
                err_head_columns=eHead, tol_err_head_columns=1e-12)


def ka_resume(device='cpu'):
    """Checkpoint mid-pass (state, partial accumulators, completed batch keys) and resume in a new accumulator: the final
    statistics and J are identical (solver 2.0; 2.8 'Resume')."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, n_parts=4)
    fixed = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    full = M.pass_stats(parts, st, fixed=fixed, gemm=F64)
    acc = M.PassAccumulator(st, fixed=fixed, gemm=F64)
    for i in (0, 1):
        acc.add(parts[i], key=i)
    with tempfile.TemporaryDirectory() as d:
        p = M.save_checkpoint(Path(d) / 'ckpt.pt', st, acc, extra=dict(pass_index=3, J_trace=[1.0, 0.5]))
        st2, accsd, extra = M.load_checkpoint(p, dev)
    acc2 = M.PassAccumulator(st2, fixed=fixed, gemm=F64).load_state_dict(accsd)
    for i in range(len(acc2.keys), len(parts)):
        acc2.add(parts[i], key=i)
    res = acc2.finalize()
    eS = max(float((getattr(full, k) - getattr(res, k)).abs().max()) for k in ('dT', 'Qc', 'Qt', 'sq'))
    eJ = abs(float(M.objective(full, st)['total'] - M.objective(res, st2)['total']))
    eState = max(_maxabs(st.W, st2.W), _maxabs(st.B, st2.B), _maxabs(st.heads.U, st2.heads.U), _maxabs(st.mu_c, st2.mu_c))
    tol = 0.0 if dev.type == 'cpu' else 1e-12
    r = _res(err_stats=eS, tol_err_stats=tol, err_J=eJ, tol_err_J=tol, err_state=eState, tol_err_state=0.0)
    r['keys'] = acc2.keys
    r['extra'] = extra
    return r


def ka_zero_geography(device='cpu'):
    """Visual inference and the visual statistics use no query GPS and no head prediction (amendment §1.2, §6; spec §5):
    theta is bit-identical when the coordinates are perturbed or removed and when a head model is attached or its
    coefficients change; so are the Set B statistics of a pass. A view with a missing coordinate keeps its whole visual loss
    and has a zero geographic term, its mass not reassigned (R55; amendment §1.1): in the token-level J the geographic mass
    is the known-coordinate mass, and the visual terms equal those of the same stream with every coordinate known."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, missing=2)
    bare = replace(st, heads=None)
    th = M.view_solve(b, bare, 'kappa', None, F64)
    b2 = schema.ViewBatch(**{**b.__dict__, 'coords': b.coords + 1234.5})
    b3 = schema.ViewBatch(**{**b.__dict__, 'coords': None})
    other = replace(st, heads=st.heads.with_U(st.heads.U * 3.0 + 1.0))
    e = max(float((th - M.view_solve(bb, ss, 'kappa', None, F64)).abs().max())
            for bb, ss in ((b2, bare), (b3, bare), (b, st), (b, other), (b3, other)))
    keys = ('dT', 'Qc', 'Qt', 'sq')
    s0 = M.pass_stats(parts, bare, dense_data=True, gemm=F64)
    eS = 0.0
    for ss, pp in ((st, parts), (other, parts), (other, [schema.ViewBatch(**{**p.__dict__, 'coords': None}) for p in parts])):
        s1 = M.pass_stats(pp, ss, dense_data=True, gemm=F64)
        eS = max(eS, max(float((getattr(s0, k) - getattr(s1, k)).abs().max()) for k in keys),
                 abs(float(M.objective(s0, bare)['total'] - M.objective(s1, ss)['total'])))
    tb = M.as_torch(b, dev)
    f = M.f_of(tb, st)
    miss = ~M.known_coords(tb)
    joint = replace(st, pen=replace(st.pen, beta=0.7))
    d = M.objective_direct([b], joint, 'kappa', per_view=True)
    v = d['views'][0]
    full = make_batch(8, n_captures=16)                         # the same stream with every coordinate known
    dv = M.objective_direct([full], bare, 'kappa', f=None, per_view=True)
    e_visual = max(_maxabs(v[k], dv['views'][0][k]) for k in ('t', 'scene', 'ridge', 'theta'))
    e_T = abs(float(d['T'] - dv['T'])) + abs(float(d['F_visual'] - dv['F_visual']))
    gm = float(d['geo_mass'])
    known_mass = float(tb.omega[~miss].sum())
    geo_ref = float((tb.omega * (~miss).to(F64) * v['geo']).sum())
    r = _res(err_visual_only=e, tol_err_visual_only=_bitwise(dev), err_stats=eS, tol_err_stats=_bitwise(dev),
             f_missing=float(f[miss].abs().max()), tol_f_missing=0.0, err_visual_loss=e_visual, tol_err_visual_loss=_bitwise(dev),
             err_visual_terms=e_T, tol_err_visual_terms=_bitwise(dev), err_geo_mass=abs(gm - known_mass),
             tol_err_geo_mass=1e-15, err_geo_fit=abs(float(d['geo_fit']) - geo_ref), tol_err_geo_fit=1e-14,
             err_total=abs(float(d['total'] - (d['T'] + joint.pen.alpha * (d['F_visual'] + 0.7 * d['F_geo'])))),
             tol_err_total=1e-14)
    r.update(n_missing=int(miss.sum()), f_known_max=float(f[~miss].abs().max()), geo_mass=gm,
             missing_view_scene_min=float(v['scene'][miss].min()), missing_delta=bool(v['delta'][miss].any()),
             geo_excluded=float((tb.omega * miss.to(F64) * v['geo']).sum()))
    r['ok'] = r['ok'] and int(miss.sum()) > 0 and r['f_known_max'] > 0 and gm < 1.0 and r['missing_view_scene_min'] > 0 \
        and not r['missing_delta'] and r['geo_excluded'] > 0
    return r


def ka_kernel(device='cpu'):
    """Kernel whitening and centring (solver a8, a9; 2.8 'Kernel whitening'): R R^T = K + 1e-6 I; f = (k(s,Z) - kbar) beta
    with beta = R^-T U equals phi U; ||U||^2 = beta^T (K + 1e-6 I) beta; C_known[f] = 0; omitted energy equals the dense
    formula, is ~0 at landmarks and ~1 far away; the centred version is >= 0."""
    dev = _dev(device)
    g = torch.Generator().manual_seed(2)
    Z = torch.tensor(ORIGIN, dtype=F64) + 20_000.0 * torch.rand(5, 2, generator=g, dtype=F64)
    Z = Z.to(dev)
    feat = G.nystrom(Z, 6_000.0)
    s = torch.tensor(ORIGIN, dtype=F64).to(dev) + 25_000.0 * torch.rand(40, 2, generator=g, dtype=F64).to(dev)
    s[7] = float('nan')
    w = torch.rand(40, generator=g, dtype=F64).to(dev)
    feat.fit_centring(s, w)
    U = torch.randn(5, 3, generator=g, dtype=F64).to(dev)
    K = G.matern32(G.dist(Z, Z), 6_000.0)
    eR = _maxabs(feat.R @ feat.R.T, K + 1e-6 * torch.eye(5, dtype=F64, device=dev))
    beta = feat.beta(U)
    f1 = feat.f(s, U)
    f2 = feat.phi(s) @ U
    known = torch.isfinite(s).all(1)
    kk = G.matern32(G.dist(s[known], Z), 6_000.0)
    f3 = (kk - feat.kbar) @ beta
    eF = max(_maxabs(f1, f2), _maxabs(f1[known], f3), float(f1[~known].abs().max()))
    eU = abs(float((U ** 2).sum() - (beta * ((K + 1e-6 * torch.eye(5, dtype=F64, device=dev)) @ beta)).sum()))
    eC = float(((w[known][:, None] * f1[known]).sum(0) / w[known].sum()).abs().max())
    om = G.omitted_energy(feat, s)
    ref = 1.0 - (kk * torch.linalg.solve(K + 1e-6 * torch.eye(5, dtype=F64, device=dev), kk.T).T).sum(1)
    eO = _maxabs(om[known], ref)
    at_lm = float(G.omitted_energy(feat, Z).abs().max())
    far = float(G.omitted_energy(feat, Z[:1] + 1e6).min())
    oc = G.omitted_energy_centred(feat, s, s[known], w[known])
    r = _res(err_R=eR, tol_err_R=1e-12, err_f=eF, tol_err_f=1e-12, err_norm=eU, tol_err_norm=1e-10, err_centre=eC,
             tol_err_centre=1e-12, err_omitted=eO, tol_err_omitted=1e-12, at_landmarks=at_lm, tol_at_landmarks=1e-5)
    r.update(far=far, centred_min=float(oc[known].min()))
    r['ok'] = r['ok'] and far > 1.0 - 1e-12 and float(oc[known].min()) > -1e-10 and bool(torch.isnan(om[~known]).all())
    return r


def ka_no_target_leakage(device='cpu'):
    """Engine side of spec §12 'no target-group leakage': the engine fits only the batches it is given. A visual fit on the
    fit stream (closed-form PCA start, 3 passes) has zero loading on an atom present only in co-located selection tokens,
    in every atom-space object it fits (W, mu_c, mu and the fields W B_c); the positive control appends the selection batch
    to the fit stream (a planted leak) and the same measurement is nonzero, so this check can fail. pi has no atom
    coordinate. Whether selection rows can reach a fit stream, and that the fitted state is bit-identical when selection
    values change, is decided where streams are formed (identity.load_views, archive) and belongs to the known-answer suite
    there (checks.py), not to the engine."""
    dev = _dev(device)
    fit, sel = sentinel_split()
    D = fit.dim

    def fitted_loading(batches):
        st = make_state(batches, H=4, Q=2, device=dev)
        fixed = M.fixed_dense(batches, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
        Ws, _, _ = M.closed_form_q0(fixed.S, fixed.Sb, 0.0, st.H)
        st, _, _ = M.run_passes(batches, replace(st, W=Ws), fixed=fixed,
                                tracker=M.Convergence(rel=0.0, passes=10 ** 6, max_passes=3), gemm=F64)
        load = max(float(st.W[D - 1].abs().max()), float(st.mu_c[:, D - 1].abs().max()), float(st.mu[D - 1].abs()))
        return max(load, float(torch.einsum('dh,chq->cdq', st.W, st.B)[:, D - 1].abs().max()))

    clean, leaked = fitted_loading([fit]), fitted_loading([fit, sel])
    r = _res(sentinel_loading=clean, tol_sentinel_loading=1e-14)
    r['planted_leak_loading'] = leaked
    r['ok'] = r['ok'] and leaked > 1e-6
    return r


def ka_guards(device='cpu'):
    """The engine refuses inputs under which J would silently be another polynomial or another model: fixed arrays of
    another stream (tr S), another shrink rule (S_b), another lambda_a; a bare S_b that disagrees with the pass at its
    basis; a one-shot iterator for a multi-pass computation; the scene sign rule without the state (W, B); and, after the
    amendment of 2026-10-02: a geographic weight handed to the visual pass, a visual update or visual passes at beta > 0
    (the joint criterion is joint.py's), a head prediction offered to a training solve, a head model read on a batch
    delivered without coordinates, and an uncentred head bank. Consistent inputs pass (the benchmark's two shapes: a whole
    stream against its own fixed arrays, one batch against fixed_dense of itself; a carried head model at beta = 0)."""
    dev = _dev(device)
    b, parts, st = _geo_setup(dev, alpha=0.5)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)

    def refused(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        return False

    out = {}
    out['consistent_accepted'] = not refused(lambda: M.pass_stats(parts, st, fixed=fx, gemm=F64))
    out['one_batch_accepted'] = not refused(lambda: M.pass_stats(parts[:1], st, gemm=F64,
                                                                 fixed=M.fixed_dense(parts[:1], st.mu_c, 'kappa',
                                                                                     st.pen.lambda_a)))
    other = make_batch(31, n_captures=16)
    out['other_stream'] = refused(lambda: M.pass_stats([other], st, fixed=fx, gemm=F64))
    out['other_shrink'] = refused(lambda: M.pass_stats(parts, st, shrink=1.0, fixed=fx, gemm=F64))
    out['other_lambda_a'] = refused(lambda: M.pass_stats(parts, replace(st, pen=replace(st.pen, lambda_a=0.07)), fixed=fx,
                                                         gemm=F64))
    bare_k = M.Fixed(fx.S, fx.trS, M.SymOp(dense=M.accumulate_Sb(parts, st.mu_c, 1.0, st.pen.lambda_a, gemm=F64)),
                     lambda_a=st.pen.lambda_a)          # a bare S_b of the kappa = 1 rule, presented without its record
    out['bare_Sb_mismatch'] = refused(lambda: M.pass_stats(parts, st, fixed=bare_k, gemm=F64))
    out['one_shot_iterator'] = refused(lambda: M.fixed_dense((p_ for p_ in parts), st.mu_c, 'kappa', 0.05), TypeError)
    out['one_shot_run_passes'] = refused(lambda: M.run_passes(iter(parts), st, fixed=fx, gemm=F64), TypeError)
    th = M.view_solve(b, st, 'kappa', None, F64)
    out['scene_sign_without_state'] = refused(lambda: M.scene_rotation(th, M.as_torch(b).omega, None))
    # amendment of 2026-10-02
    stats = M.pass_stats(parts, st, fixed=fx, gemm=F64)
    out['geo_weight_refused'] = refused(lambda: M.pass_stats(parts, st, geo=lambda tb: tb.omega, fixed=fx, gemm=F64))
    joint = replace(st, pen=replace(st.pen, beta=1.0))
    out['beta_update_B'] = refused(lambda: M.update_B(joint, stats))
    out['beta_update_W'] = refused(lambda: M.update_W(joint, stats))
    out['beta_try_step'] = refused(lambda: M.try_step(joint, joint, stats, 'W'))
    out['beta_run_passes'] = refused(lambda: M.run_passes(parts, joint, fixed=fx, gemm=F64))
    out['beta_objective_is_visual'] = float(M.objective(stats, joint)['total']) == float(M.objective(stats, st)['total'])
    tb0 = M.as_torch(parts[0], dev)
    f0 = M.f_of(tb0, st)
    out['training_f_refused'] = refused(lambda: M.init_B(parts, st, 'kappa', st.Q + 1, iters=1, f=lambda tb: f0))
    nocoord = [schema.ViewBatch(**{**p_.__dict__, 'coords': None}) for p_ in parts]
    out['no_coordinates_f'] = refused(lambda: M.f_of(M.as_torch(nocoord[0], dev), st))
    out['no_coordinates_direct'] = refused(lambda: M.objective_direct(nocoord, st, 'kappa'))
    raw = G.HeadBank([G.NystromFeatures(h.Z, h.length) for h in st.heads.heads], st.heads.width, st.heads.U)
    out['uncentred_bank'] = refused(lambda: M.f_of(tb0, replace(st, heads=raw)))
    return dict(out, ok=bool(all(out.values())))


KNOWN_ANSWERS = dict(sparse_dense_loss=ka_sparse_dense_loss, support_normalisation=ka_support_normalisation,
                     token_order=ka_token_order, masked_cells=ka_masked_cells, schur_dense=ka_schur_dense,
                     fast_gemm=ka_fast_gemm, statistics_identity=ka_statistics_identity, monotonicity=ka_monotonicity,
                     closed_forms=ka_closed_forms, planted=ka_planted, mask_diagnostics=ka_mask_diagnostics,
                     rotations=ka_rotations, rank_extension=ka_rank_extension, resume=ka_resume,
                     zero_geography=ka_zero_geography, kernel=ka_kernel, no_target_leakage=ka_no_target_leakage,
                     guards=ka_guards)


def run_known_answers(device='cpu', names=None):
    """Run the engine known answers on a device; returns {name: result dict}. For checks.py."""
    return {k: fn(device) for k, fn in KNOWN_ANSWERS.items() if names is None or k in names}

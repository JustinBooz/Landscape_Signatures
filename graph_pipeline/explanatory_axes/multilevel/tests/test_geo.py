"""Geographic kernel and global heads (geo.py; spec §4.3; amendment §1, §2; solver a8, a9, I5): kernel, landmarks, Nyström
whitening and centring, omitted energy, sparse rows, the global head bank as a head model, the amended rules (data weight
omega_i delta_i, shrink kappa, representation local_nystrom_windows) and the production refusals. The local window
features, head solvers and the joint criterion are tested in test_geo_local.py, test_geo_heads.py and test_joint.py. CPU
always; CUDA when visible (skipped otherwise).

Run: cd graph_pipeline && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 python -m pytest -x -q explanatory_axes/multilevel/tests/test_geo.py
"""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from explanatory_axes.multilevel import config as C
from explanatory_axes.multilevel import geo as G
from explanatory_axes.multilevel import model as M
from explanatory_axes.multilevel import synth_engine as SE

torch.set_num_threads(4)
F64 = torch.float64
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no visible CUDA device'))]


def _pts(n, seed, extent=30_000.0, device='cpu'):
    g = torch.Generator().manual_seed(seed)
    return (torch.tensor(SE.ORIGIN, dtype=F64) + extent * torch.rand(n, 2, generator=g, dtype=F64)).to(device)


@pytest.mark.parametrize('device', DEVICES)
def test_kernel_whitening_centring_omitted_energy(device):
    """R R^T = K + 1e-6 I; f = (k - kbar) R^-T U = phi U; ||U||^2 = beta^T (K + 1e-6 I) beta; C_known[f] = 0; omitted energy
    equals the dense formula, ~jitter at landmarks, 1 far away; centred version >= 0 (solver 2.8 'Kernel whitening')."""
    r = SE.ka_kernel(device)
    assert r['ok'], r


def test_matern32_values():
    """k(0) = 1, k(l) = (1 + sqrt 3) e^-sqrt 3, monotone decreasing, the registered kernel and jitter (spec §4.3)."""
    assert C.CONTRACT['kernel']['value'] == 'matern32' and G.JITTER == 1e-6
    r = torch.tensor([0.0, 35.0, 70.0, 1e6], dtype=F64)
    k = G.matern32(r, 35.0)
    assert float(k[0]) == 1.0
    assert abs(float(k[1]) - (1 + math.sqrt(3)) * math.exp(-math.sqrt(3))) < 1e-15
    assert bool((k[1:] < k[:-1]).all()) and float(k[3]) < 1e-300 + 1e-200


def test_distances_keep_metres_at_lv95_magnitude():
    """Explicit differences resolve 0.6 m (the shortest registered length) at LV95 coordinates."""
    a = torch.tensor([[2_600_000.123, 1_200_000.456]], dtype=F64)
    b = a + torch.tensor([[0.36, 0.48]], dtype=F64)
    assert abs(float(G.dist(a, b)[0, 0]) - 0.6) < 1e-9


@pytest.mark.parametrize('device', DEVICES)
def test_landmarks_farthest_point(device):
    """Farthest-point traversal is deterministic, honours the recorded start, nests (prefixes are the smaller sets), has a
    non-increasing covering radius, and each pick is the farthest pool point from the earlier picks (spec §4.3)."""
    pool = _pts(300, 1, device=device)
    i16, r16, d16 = G.landmarks_fpt(pool, 16, start=5)
    i8, r8, _ = G.landmarks_fpt(pool, 8, start=5)
    assert int(i16[0]) == 5 and torch.equal(i16[:8], i8) and torch.equal(r16[:8], r8)
    assert bool((r16[1:] <= r16[:-1] + 1e-12).all())
    assert len(set(i16.tolist())) == 16
    for k in range(1, 16):
        dk = G.dist(pool, pool[i16[:k]]).min(1).values
        assert int(torch.argmax(dk)) == int(i16[k])
    assert abs(float(d16.max()) - float(r16[-1])) < 1e-9
    j16, _, _ = G.landmarks_fpt(pool, 16, start=5)
    assert torch.equal(i16, j16)
    i_other, _, _ = G.landmarks_fpt(pool, 16, start=6)
    assert int(i_other[0]) == 6


@pytest.mark.parametrize('device', DEVICES)
def test_omitted_energy_monotone_in_nested_landmarks(device):
    """Nested landmark hierarchies never increase the omitted energy (posterior variance with jittered landmark
    observations), and the represented share rho rises with m (solver I5)."""
    pool = _pts(400, 2, extent=60_000.0, device=device)
    idx, _, _ = G.landmarks_fpt(pool, 64, start=0)
    s = _pts(200, 3, extent=60_000.0, device=device)
    prev = None
    for m in (8, 16, 32, 64):
        e = G.omitted_energy(G.nystrom(pool[idx[:m]], 5_000.0), s)
        if prev is not None:
            assert bool((e <= prev + 1e-10).all())
        prev = e
    assert float(prev.mean()) < float(G.omitted_energy(G.nystrom(pool[idx[:8]], 5_000.0), s).mean())


@pytest.mark.parametrize('device', DEVICES)
def test_missing_coordinates(device):
    """Missing coordinates: zero feature rows, f = 0 (R55), excluded from the centring mean, NaN omitted energy."""
    Z = _pts(6, 4, device=device)
    feat = G.nystrom(Z, 8_000.0)
    s = _pts(10, 5, device=device)
    s[[2, 7]] = float('nan')
    w = torch.ones(10, dtype=F64, device=device)
    feat.fit_centring(s, w)
    known = torch.isfinite(s).all(1)
    k, _ = feat.kernel(s)
    assert float((feat.kbar - k[known].mean(0)).abs().max()) < 1e-15
    phi = feat.phi(s)
    assert float(phi[~known].abs().max()) == 0.0
    U = torch.randn(6, 3, generator=torch.Generator().manual_seed(1), dtype=F64).to(device)
    assert float(feat.f(s, U)[~known].abs().max()) == 0.0
    assert bool(torch.isnan(G.omitted_energy(feat, s)[~known]).all())


@pytest.mark.parametrize('device', DEVICES)
def test_sparse_rows_match_dense(device):
    """SparseRows (CSR plus centring vector) reproduce the dense centred rows in every product the engine forms."""
    g = torch.Generator().manual_seed(7)
    raw = torch.randn(9, 5, generator=g, dtype=F64)
    raw[raw.abs() < 0.8] = 0.0
    raw[3] = 0.0
    known = torch.ones(9, dtype=torch.bool)
    known[3] = False
    center = torch.randn(5, generator=g, dtype=F64)
    dense = torch.where(known[:, None], raw - center, torch.zeros_like(raw)).to(device)
    sp = G.SparseRows(raw.to_sparse_csr().to(device), center.to(device), known.to(device))
    X = torch.randn(5, 4, generator=g, dtype=F64).to(device)
    Y = torch.randn(9, 4, generator=g, dtype=F64).to(device)
    w = torch.rand(9, generator=g, dtype=F64).to(device)
    assert float((G.fmm(sp, X) - dense @ X).abs().max()) < 1e-13
    assert float((G.ftmm(sp, Y) - dense.T @ Y).abs().max()) < 1e-13
    assert float((G.fgram(sp, w) - dense.T @ (w[:, None] * dense)).abs().max()) < 1e-13
    both = G.fcat([dense[:, :2], sp])
    assert isinstance(both, G.SparseRows)
    assert float((G.fmm(both, torch.cat([X[:2], X], 0)) - torch.cat([dense[:, :2], dense], 1) @ torch.cat([X[:2], X], 0)).abs().max()) < 1e-13




@pytest.mark.parametrize('device', DEVICES)
def test_head_bank(device):
    """f = phi U through the cached R^-T U; with_U leaves the original bank intact (transforms live in the bank, not in the
    shared heads); zero-column insertion and a-rotation preserve predictions in the matching coordinates; state_dict
    round-trips exactly; penalty = ||U||_F^2."""
    dev = torch.device(device)
    b = SE.make_batch(61, n_captures=10, missing_coord=1)
    bank = SE.make_bank([b], 7, device=dev)
    xy = torch.as_tensor(b.coords, dtype=F64, device=dev)
    f0 = bank.f(xy)
    assert float((f0 - bank.phi(xy) @ bank.U).abs().max()) < 1e-12
    other = bank.with_U(bank.U * 3.0 + 1.0)
    assert torch.equal(bank.f(xy), f0)
    assert float((other.f(xy) - bank.phi(xy) @ other.U).abs().max()) < 1e-11
    ins = bank.insert_columns(5, 2)
    fi = ins.f(xy)
    assert ins.width == 9 and float((fi[:, :5] - f0[:, :5]).abs().max()) < 1e-14 and float((fi[:, 7:] - f0[:, 5:]).abs().max()) < 1e-14
    assert float(fi[:, 5:7].abs().max()) == 0.0
    R = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(2), dtype=F64))[0].to(dev)
    rot = bank.rotate_a(R, 5)
    assert float((rot.f(xy)[:, :5] - f0[:, :5] @ R).abs().max()) < 1e-12
    back = G.HeadBank.from_state_dict(bank.state_dict(), dev)
    assert torch.equal(back.f(xy), f0)
    assert abs(float(bank.penalty() - (bank.U ** 2).sum())) == 0.0
    nan_rows = ~torch.isfinite(xy).all(1)
    assert float(f0[nan_rows].abs().max()) == 0.0 and float(f0[~nan_rows].abs().max()) > 0.0


@pytest.mark.parametrize('device', DEVICES)
def test_centring_stream_equals_single_array(device):
    """kbar accumulated over a stream of (coords, omega) batches equals the single-array mean (float64 sums)."""
    dev = torch.device(device)
    b = SE.make_batch(62, n_captures=12)
    parts = SE.split(b, 3)
    bank = SE.make_bank([b], 4, device=dev)
    k1 = [h.kbar.clone() for h in bank.heads]
    xy = torch.as_tensor(b.coords, dtype=F64, device=dev)
    other = SE.make_batch(64, n_captures=9)                       # re-centre on another stream first, so equality is earned
    moved = bank.fit_centring(torch.as_tensor(other.coords, dtype=F64, device=dev),
                              torch.as_tensor(other.omega, dtype=F64, device=dev))
    assert all(float((h.kbar - k).abs().max()) > 1e-6 for h, k in zip(moved.heads, k1))
    back = moved.fit_centring_stream((torch.as_tensor(p.coords, dtype=F64, device=dev),
                                      torch.as_tensor(p.omega, dtype=F64, device=dev)) for p in parts)
    for h, k in zip(back.heads, k1):
        assert float((h.kbar - k).abs().max()) < 1e-15
    assert float((back.f(xy) - bank.f(xy)).abs().max()) < 1e-12


def test_cg_and_spd_solve():
    """Conjugate gradients and the dense Cholesky solve agree on SPD systems, dense and sparse; a singular dense system
    falls back to the pseudoinverse."""
    g = torch.Generator().manual_seed(3)
    A = torch.randn(12, 12, generator=g, dtype=F64)
    A = A @ A.T
    R = torch.randn(12, 3, generator=g, dtype=F64)
    Xd = G.spd_solve(A, 0.1, R, 'dense')
    Xc = G.spd_solve(A, 0.1, R, 'cg')
    Xs = G.spd_solve(A.to_sparse_csr(), 0.1, R)
    ref = torch.linalg.solve(A + 0.1 * torch.eye(12, dtype=F64), R)
    assert max(float((X - ref).abs().max()) for X in (Xd, Xc, Xs)) < 1e-8
    S = torch.zeros(4, 4, dtype=F64)
    S[0, 0] = 1.0
    X = G.spd_solve(S, 0.0, torch.ones(4, 1, dtype=F64), 'dense')
    assert torch.isfinite(X).all() and abs(float(X[0, 0]) - 1.0) < 1e-12


def test_production_refuses_pending_amendments():
    """Heads and geographic weights refuse in production until their implementation is certified; the smoke generation
    runs the recorded design uncertified only behind --placeholder-amendments (amendment §7). The amended rules: the
    geographic data weight is exactly omega_i delta_i (no kappa), the view shrink stays kappa, the registered
    representation is local_nystrom_windows; the pre-review placeholder kinds are refused. A global Nyström bank can
    still be built (global_bank), as the alternative that must pass the same numerical checks (amendment §2.2)."""
    prod = C.generation(C.GEN_PRODUCTION)
    for fn in (G.representation_rule, G.geo_weight_rule):
        with pytest.raises(C.AmendmentPending):
            fn(prod)
    with pytest.raises(C.AmendmentPending):
        G.representation_rule(C.generation(C.GEN_SMOKE))
    smoke = C.generation(C.GEN_SMOKE, placeholder_amendments=True)
    rep, wr = G.representation_rule(smoke), G.geo_weight_rule(smoke)
    assert rep['placeholder'] and not rep['certified'] and rep['kind'] == 'local_nystrom_windows'
    assert wr['placeholder'] and wr['geo_weight'] == 'omega_delta' and G.shrink_spec(wr) == 'kappa'
    om = torch.tensor([0.25, 0.25, 0.5], dtype=F64)
    delta = torch.tensor([True, False, True])
    assert torch.equal(G.geo_weight(wr, om, delta), torch.tensor([0.25, 0.0, 0.5], dtype=F64))
    with pytest.raises(NotImplementedError):
        G.geo_weight(dict(geo_weight='kappa'), om, delta)
    with pytest.raises(NotImplementedError):
        G.shrink_spec(dict(kind='kappa_literal_spec'))
    b = SE.make_batch(63, n_captures=12)
    xy = torch.as_tensor(b.coords, dtype=F64)
    pool = torch.unique(xy, dim=0)
    with pytest.raises(NotImplementedError):
        G.build_bank(dict(kind='nystrom_landmarks_at_registered_lengths', landmarks=8), pool, [5_000.0], 6)
    w = torch.as_tensor(b.omega)
    bank, rec = G.global_bank(pool, [5_000.0, 20_000.0], 6, coords=xy, weight=w, landmarks=8)
    assert bank.m == 16 and rec['kind'] == 'global_nystrom' and rec['start'] == 0 and len(rec['landmark_index']) == 8
    f = bank.with_U(torch.randn(16, 6, generator=torch.Generator().manual_seed(1), dtype=F64)).f(xy)
    assert float(((w[:, None] * f).sum(0) / w.sum()).abs().max()) < 1e-14
    back = M.state_from_dict(dict(M.state_dict(SE.make_state([b], H=4, Q=2)), heads=bank.state_dict()))
    assert isinstance(back.heads, G.HeadBank) and bank.state_dict()['kind'] == 'bank' and G.HEAD_LOADERS['bank']


# ------------------------------------------------------------------------------------------------ review fixes (2026-10-02)
@pytest.mark.parametrize('device', DEVICES)
def test_centring_copy_on_write(device):
    """Heads are immutable once centred (review finding: re-centring a copied bank or a cloned state moved the original's
    predictions and broke its C[f] = 0). Re-centring returns a new bank of re-centred copies; a centred head refuses
    in-place re-centring; copies share landmarks and factor."""
    dev = torch.device(device)
    b = SE.make_batch(61, n_captures=10)
    xy = torch.as_tensor(b.coords, dtype=F64, device=dev)
    w = torch.as_tensor(b.omega, dtype=F64, device=dev)
    bankA = SE.make_bank([b], 7, device=dev)
    f0 = bankA.f(xy).clone()
    half = SE.make_batch(99, n_captures=10)
    hxy, hw = torch.as_tensor(half.coords, dtype=F64, device=dev), torch.as_tensor(half.omega, dtype=F64, device=dev)
    bankB = bankA.copy().fit_centring(hxy, hw)
    assert torch.equal(bankA.f(xy), f0) and float(((w[:, None] * bankA.f(xy)).sum(0)).abs().max()) < 1e-14
    assert float(((hw[:, None] * bankB.f(hxy)).sum(0) / hw.sum()).abs().max()) < 1e-14
    assert all(hb.Z is ha.Z and hb.R is ha.R and hb is not ha for ha, hb in zip(bankA.heads, bankB.heads))
    st = SE.make_state([b], H=4, Q=3, device=dev)
    st = replace(st, heads=bankA)
    c = st.clone()
    c = replace(c, heads=c.heads.fit_centring(hxy, hw))
    assert torch.equal(st.heads.f(xy), f0)
    with pytest.raises(ValueError):
        bankA.heads[0].fit_centring(hxy, hw)
    rec = bankB.centring_record()
    assert all(r['centred'] and r['weight_sum'] > 0 and len(r['kbar_sha256']) == 64 for r in rec)
    back = G.HeadBank.from_state_dict(bankB.state_dict(), dev)
    assert [h['kbar_sha256'] for h in back.centring_record()] == [h['kbar_sha256'] for h in rec]
    assert torch.equal(back.f(hxy), bankB.f(hxy))


@pytest.mark.parametrize('device', DEVICES)
def test_uncentred_heads_refused(device):
    """A bank whose kernel rows were never centred (spec §4.3) is refused wherever a head model is read (review finding:
    a bank built without coordinates returned uncentred heads); global_bank requires the training coordinates and masses
    and records the centring in its receipt."""
    dev = torch.device(device)
    b, parts, st = SE._geo_setup(dev)
    raw = G.HeadBank([G.NystromFeatures(h.Z, h.length) for h in st.heads.heads], st.heads.width, st.heads.U)
    fx = M.fixed_dense(parts, st.mu_c, 'kappa', st.pen.lambda_a, gemm=F64)
    tb = M.as_torch(b, dev)
    for fn in (lambda: M.f_of(tb, replace(st, heads=raw)), lambda: M.objective_direct(parts, replace(st, heads=raw)),
               lambda: raw.require_centred()):
        with pytest.raises(ValueError, match='centred'):
            fn()
    xy = torch.as_tensor(b.coords, dtype=F64)
    pool = torch.unique(xy, dim=0)
    with pytest.raises(ValueError):
        G.global_bank(pool, [5_000.0], 6, None, None, landmarks=8)
    bank, rec = G.global_bank(pool, [5_000.0, 20_000.0], 6, coords=xy, weight=torch.as_tensor(b.omega), landmarks=8)
    assert len(rec['centring']) == 2 and all(r['centred'] and r['weight_sum'] > 0 for r in rec['centring'])
    bank.require_centred()

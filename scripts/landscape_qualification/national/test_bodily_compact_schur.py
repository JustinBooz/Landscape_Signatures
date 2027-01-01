"""Tiny full-graph oracle for exact compact observation support."""
import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_compact_schur import (
    CompactObservedInverse, CompactCrossAction, CompactFitRHS, CompactSchur)
from scripts.landscape_qualification.national.bodily_metric_operator import Alpha2Action, assemble_p1
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk, QObservationOperator
from scripts.landscape_qualification.national.bodily_scalar_factor_adapter import (
    ScalarFactorAdapter, BACKEND, COORDINATE_RULE)
from scripts.landscape_qualification.national.bodily_structured_q import StructuredQAction


def scalar_fixture():
    n = 5
    M, S = assemble_p1(np.array([0, 1, 3]), np.array([1, 2, 4]),
                       np.array([.7, .4, 1.1]), n)
    R = sp.diags([.9, 0, .7, .8, 0], format='csr')
    kappa, lam = .7, 1.3
    mixed = DirectStructuredMixed(M, S, R, lambda x: S@x,
                                  kappa=kappa, lam=lam, factorize_now=False)
    D = sp.diags(mixed.equilibration, format='csc')
    A = (D@mixed.K@D).tocsc()
    class DenseFactor:
        is_numeric = True
        itype = np.dtype('int64')
        shape = A.shape
        def solve(self, rhs):
            return np.linalg.solve(A.toarray(), rhs)
    mixed.factor = DenseFactor()
    binding = dict(n=n, kappa=kappa, **{'lambda': lam},
        M_sha256='1'*64, S_sha256='2'*64, R_sha256='3'*64,
        factor_backend=BACKEND, coordinate_rule=COORDINATE_RULE)
    scalar = ScalarFactorAdapter(mixed, binding, max_columns=3, tile_rows=2)
    mass, stiff = M.toarray(), S.toarray()
    physical_h = R.toarray()+lam*(kappa**4*mass+2*kappa**2*stiff+
                                  stiff@np.linalg.solve(mass, stiff))
    observed = np.array([0, 2, 3], np.int64)
    return mixed, scalar, physical_h, observed


def test_compact_inverse_and_full_joint_schur_with_unseen_nodes():
    rng = np.random.default_rng(20270102)
    mixed, scalar, H, observed = scalar_fixture()
    n, no, hcols, nq = mixed.n, len(observed), 5, 4
    assert set(range(n))-set(observed) == {1, 4}
    assert mixed.coords.count == 2
    inverse = CompactObservedInverse(scalar, observed, max_columns=128, tile_rows=2)
    E = np.eye(n)[observed]
    b = rng.normal(size=(no, 3))
    got = np.empty_like(b)
    inverse.apply(b, got)
    np.testing.assert_allclose(got, E@np.linalg.solve(H, E.T@b), rtol=2e-8, atol=2e-9)
    assert inverse.memory_contract(128)['full_n_by_hblock_bytes'] == 0
    wide = rng.normal(size=(no, 128)); wide_out = np.empty_like(wide)
    inverse.apply(wide, wide_out)
    np.testing.assert_allclose(wide_out, E@np.linalg.solve(H, E.T@wide), rtol=2e-8, atol=2e-9)
    # The compact source and solution still depend on unseen graph nodes.
    full_solution = np.linalg.solve(H, E.T@b)
    assert np.linalg.norm(full_solution[[1, 4]]) > 1e-6
    AQ = rng.normal(size=(nq, nq)); AQ = AQ.T@AQ+np.eye(nq)*3
    J = rng.normal(size=(no*hcols, nq))*.04
    Jfull = np.zeros((n*hcols, nq))
    for a, node in enumerate(observed):
        Jfull[node*hcols:(node+1)*hcols] = J[a*hcols:(a+1)*hcols]
    Hbig = np.kron(H, np.eye(hcols))
    K = np.block([[Hbig, Jfull], [Jfull.T, AQ]])
    assert np.linalg.eigvalsh(K).min() > 0
    b_h = rng.normal(size=(no, hcols)); b_q = rng.normal(size=(1, nq))
    full_bh = np.zeros((n, hcols)); full_bh[observed] = b_h
    direct = np.linalg.solve(K, np.r_[full_bh.ravel(), b_q.ravel()])
    h_direct = direct[:n*hcols].reshape(n, hcols)
    q_direct = direct[n*hcols:].reshape(1, nq)
    def aq(q, out): out[:] = (AQ@q.ravel()).reshape(1, nq)
    def j(q, lo, hi, out):
        for a in range(no):
            out[a] = (J[a*hcols+lo:a*hcols+hi]@q.ravel())
    def jt(h, lo, hi, out):
        for a in range(no):
            out[0] += J[a*hcols+lo:a*hcols+hi].T@h[a]
    def rhs_h(lo, hi, out): out[:] = b_h[:, lo:hi]
    core = CompactSchur(hcols, 3, no, aq, j, jt, inverse.apply, rhs_h)
    q_rhs = np.empty_like(b_q); work = np.empty_like(b_q)
    hr = np.empty((no, 3)); hs = np.empty_like(hr)
    core.rhs(b_q, q_rhs, work, hr, hs)
    q_action = np.empty_like(b_q)
    core.action(q_direct, q_action, work, hr, hs)
    np.testing.assert_allclose(q_action, q_rhs, rtol=2e-8, atol=2e-9)
    h_observed = np.empty((no, hcols))
    core.recover_observed_h(q_direct, hr, hs,
        lambda lo, hi, block: h_observed.__setitem__((slice(None), slice(lo, hi)), block))
    np.testing.assert_allclose(h_observed, h_direct[observed], rtol=2e-8, atol=2e-9)
    assert np.all(Jfull[np.r_[1*hcols:2*hcols, 4*hcols:5*hcols]] == 0)


def test_compact_cross_matches_full_q_observation_and_adjoint():
    rng = np.random.default_rng(17)
    mixed, _, _, observed = scalar_fixture()
    n, H = mixed.n, 3
    metric = Alpha2Action(mixed.M, mixed.S, mixed.kappa)
    mixed.stiffness = metric.stiffness
    B = rng.normal(size=(64, H, 64))/8
    cells = np.zeros((2, 64)); cells[0, 0] = 1.; cells[1, 1] = 1.
    chunk = AttachmentChunk(np.array([0, 1, 2]), np.array([0, 3]),
        np.array([2, 3]), np.full((2, 2), .5),
        np.tile(np.array([1/3, 1/6, 1/3]), (2, 1)), cells,
        np.array([1., 1.]))
    obs = QObservationOperator(B, n, 2., capture_tile=2, candidate_tile=1)
    qa = StructuredQAction(obs, lambda: [chunk], metric, mixed,
                           np.empty((n, 64)), lambda_q=1.1, tile_rows=2)
    cross = CompactCrossAction(qa, lambda: [chunk], observed,
                               np.empty((64, 2, 64)), candidate_tile=1, tile_rows=2)
    q = rng.normal(size=(n, 64))
    h = rng.normal(size=(len(observed), 2))
    jq = np.empty_like(h)
    cross.j_compact(q, 0, 2, jq)
    physical_q = np.empty_like(q)
    for i in range(n):
        root = qa.roots[qa.labels[i]]
        physical_q[i] = q[i]+(q[root] if i != root else 0.)
    expected_full = obs.action_q_to_h_block(physical_q, B[:, :2], [chunk])
    np.testing.assert_allclose(jq, expected_full[observed], rtol=1e-12, atol=1e-12)
    jt = np.zeros_like(q)
    cross.jt_compact(h, 0, 2, jt)
    full_h = np.zeros((n, 2)); full_h[observed] = h
    expected_phys = obs.action_h_block_to_q(full_h, B[:, :2], [chunk])
    expected = expected_phys.copy()
    for i in range(n):
        root = qa.roots[qa.labels[i]]
        if i != root:
            expected[root] += expected_phys[i]
    np.testing.assert_allclose(jt, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sum(jq*h), np.sum(q*jt), rtol=1e-12, atol=1e-12)
    import pytest
    with pytest.raises(ValueError, match='outside exact observation support'):
        bad = AttachmentChunk(chunk.candidate_ptr, np.array([0, 4]), chunk.v,
                              chunk.first, chunk.second, chunk.cells, chunk.g)
        CompactCrossAction(qa, lambda: [bad], observed,
                           np.empty((64, 2, 64))).j_compact(q, 0, 2, jq)


def test_compact_original_fit_rhs_matches_full_scatter_without_full_h_block(tmp_path):
    _, _, _, observed = scalar_fixture()
    H = 3
    cells = np.zeros((2, 64)); cells[:, 0] = 1.
    chunk = AttachmentChunk(np.array([0, 1, 2]), np.array([0, 3]),
        np.array([2, 3]), np.full((2, 2), .5),
        np.tile(np.array([1/3, 1/6, 1/3]), (2, 1)), cells,
        np.array([1., 1.]))
    stage_path = tmp_path/'h_columns.npy'
    stage = np.lib.format.open_memmap(stage_path, mode='w+', dtype=np.float32,
                                      shape=(2, H+64), fortran_order=True)
    stage[:, :H] = np.array([[1., 2., 3.], [4., 5., 6.]])
    stage.flush(); del stage
    class Fit:
        nodes, width, fit_rows, G = 5, H+64, 2, 2.
        paths = {'stage_target': stage_path}
        def _assert_file(self, _name): pass
        def _fit_chunks(self): yield chunk, np.array([0, 1])
    rhs = CompactFitRHS(Fit(), observed, max_columns=128)
    out = np.empty((len(observed), H))
    rhs.fill(0, H, out)
    full = np.zeros((5, H))
    h = np.array([[1., 2., 3.], [4., 5., 6.]])
    np.add.at(full, chunk.u, h*chunk.first[:, 0, None]/2)
    np.add.at(full, chunk.v, h*chunk.first[:, 1, None]/2)
    np.testing.assert_allclose(out, full[observed], rtol=0, atol=0)

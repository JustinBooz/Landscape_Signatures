"""Independent dense full-joint fixture for streamed component adapters."""
import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_joint_adapters import JointComponentAdapters
from scripts.landscape_qualification.national.bodily_joint_schur import require_joint_accuracy
from scripts.landscape_qualification.national.bodily_metric_operator import Alpha2Action, assemble_p1
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk, QObservationOperator
from scripts.landscape_qualification.national.bodily_structured_q import StructuredQAction


class TinyFit:
    def __init__(self, chunk, b_h):
        self.chunk, self.b_h = chunk, b_h
        self.nodes, self.width, self.G = b_h.shape[0], b_h.shape[1]+64, 2.
        self.calls = 0

    def chunks_factory(self):
        self.calls += 1
        yield self.chunk

    def fill_rhs_block(self, out, first_column):
        out[:] = self.b_h[:, first_column:first_column+out.shape[1]]


def test_exact_transformed_cross_schur_and_original_physical_residual():
    rng = np.random.default_rng(20270102)
    n, hcols, qcols = 4, 9, 64
    M, S = assemble_p1(np.array([0, 2]), np.array([1, 3]),
                       np.array([.7, 1.3]), n)
    # Each capture has one P1 candidate. The two graph components are distinct.
    R = sp.csr_matrix(np.array([[1/6, 1/12, 0, 0], [1/12, 1/6, 0, 0],
                                [0, 0, 1/6, 1/12], [0, 0, 1/12, 1/6]]))
    mixed = DirectStructuredMixed(M, S, R, lambda x: S@x,
                                  kappa=.13, lam=2.2, factorize_now=False)
    metric = Alpha2Action(mixed.M, mixed.S, .13)
    mixed.stiffness = metric.stiffness
    B = np.zeros((64, hcols, 64), np.float64)
    B[:2] = rng.normal(size=(2, hcols, 64))/12
    cells = np.zeros((2, 64)); cells[0, 0] = 1.; cells[1, 1] = 1.
    chunk = AttachmentChunk(np.array([0, 1, 2]), np.array([0, 2]),
        np.array([1, 3]), np.full((2, 2), .5),
        np.tile(np.array([1/3, 1/6, 1/3]), (2, 1)), cells,
        np.array([1., 1.]))
    obs = QObservationOperator(B, n, 2., capture_tile=2, candidate_tile=1)
    q_action = StructuredQAction(obs, lambda: [chunk], metric, mixed,
                                 np.empty((n, qcols)), lambda_q=1.7, tile_rows=2)
    T = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.],
                  [0., 0., 1., 0.], [0., 0., 1., 1.]])
    spatial = .13**4*M.toarray() + 2*.13**2*S.toarray() + \
              S.toarray()@np.linalg.solve(M.toarray(), S.toarray())
    ah = R.toarray() + 2.2*spatial
    ah_big = np.kron(ah, np.eye(hcols))
    aq_big = 1.7*np.kron(spatial, np.eye(qcols))
    j_big = np.zeros((n*hcols, n*qcols))
    for edge, cell in enumerate((0, 1)):
        cmat = B[cell].T@B[cell]
        for a in range(2):
            for b in range(2):
                u, v = 2*edge+a, 2*edge+b
                coef = .5 * np.array([[1/3, 1/6], [1/6, 1/3]])[a, b]
                aq_big[u*qcols:(u+1)*qcols, v*qcols:(v+1)*qcols] += coef*cmat
                j_big[u*hcols:(u+1)*hcols, v*qcols:(v+1)*qcols] += coef*B[cell]
    th, tq = np.kron(T, np.eye(hcols)), np.kron(T, np.eye(qcols))
    ah_w, aq_w, j_w = th.T@ah_big@th, tq.T@aq_big@tq, th.T@j_big@tq
    full = np.block([[ah_w, j_w], [j_w.T, aq_w]])
    assert np.linalg.eigvalsh(full).min() > 0
    h_true = rng.normal(size=(n, hcols)); q_true = rng.normal(size=(n, qcols))
    x = np.r_[h_true.ravel(), q_true.ravel()]
    b_work = full@x
    b_h_phys = (np.linalg.solve(th.T, b_work[:n*hcols])).reshape(n, hcols)
    b_q_phys = (np.linalg.solve(tq.T, b_work[n*hcols:])).reshape(n, qcols)
    fit = TinyFit(chunk, b_h_phys)
    adapter = JointComponentAdapters(fit, q_action, np.empty((n, 8)),
                                     np.empty((64, 8, 64)), tile_rows=2)
    aq_out = np.empty_like(q_true)
    adapter.aq_working(q_true, aq_out)
    np.testing.assert_allclose(aq_out.ravel(), aq_w@q_true.ravel(), rtol=2e-10, atol=2e-10)
    j_out = np.empty((n, 8))
    adapter.j_working(q_true, 0, 8, j_out)
    np.testing.assert_allclose(j_out.ravel(), (j_w@q_true.ravel()).reshape(n, hcols)[:, :8].ravel(), rtol=1e-12, atol=1e-12)
    jt_out = np.zeros_like(q_true)
    adapter.jt_working(h_true[:, :8], 0, 8, jt_out)
    h_partial = np.zeros_like(h_true); h_partial[:, :8] = h_true[:, :8]
    np.testing.assert_allclose(jt_out.ravel(), j_w.T@h_partial.ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sum(j_out*h_true[:, :8]), np.sum(q_true*jt_out), rtol=1e-12, atol=1e-12)
    solve_matrix = T.T@ah@T
    def h_solve(rhs, out): out[:] = np.linalg.solve(solve_matrix, rhs)
    core = adapter.schur(h_solve)
    b_q_w = np.empty_like(q_true)
    adapter.physical_rhs_q_to_working(b_q_phys, b_q_w)
    rhs = np.empty_like(q_true); workq = np.empty_like(q_true)
    h_rhs = np.empty((n, 8)); h_sol = np.empty_like(h_rhs)
    core.rhs(b_q_w, rhs, workq, h_rhs, h_sol)
    action = np.empty_like(q_true)
    core.action(q_true, action, workq, h_rhs, h_sol)
    np.testing.assert_allclose(action, rhs, rtol=2e-9, atol=2e-9)
    bank = np.empty_like(h_true)
    core.recover_h(q_true, h_rhs, h_sol,
                   lambda lo, hi, block: bank.__setitem__((slice(None), slice(lo, hi)), block))
    np.testing.assert_allclose(bank, h_true, rtol=2e-9, atol=2e-9)
    direct = np.linalg.solve(full, b_work)
    np.testing.assert_allclose(direct, x, rtol=2e-9, atol=2e-9)
    def ah_from_working(working, physical, lo, hi, out):
        np.testing.assert_array_equal(working, bank[:, lo:hi])
        out[:] = ah@physical
    result = adapter.original_joint_residual(
        q_working=q_true, physical_bq=b_q_phys,
        h_working_reader=lambda lo, hi, out: out.__setitem__(slice(None), bank[:, lo:hi]),
        original_ah_from_working=ah_from_working,
        q_residual=np.empty_like(q_true), q_work=np.empty_like(q_true),
        h_in=np.empty((n, 8)), h_work=np.empty((n, 8)), h_rhs=np.empty((n, 8)))
    assert require_joint_accuracy(result, rtol=1e-8)
    assert result['h_relative_to_h_rhs'] < 1e-9
    assert result['q_relative_to_q_rhs'] < 1e-9
    assert fit.calls > 0
    # A short-edge deviation beside a large component constant rounds away
    # in physical H. The original-action callback must still receive d.
    bank[0, :] = 1e12
    bank[1, :] = 1e-5
    seen = []
    def precision_callback(working, physical, lo, hi, out):
        if lo == 0:
            assert working[1, 0] == 1e-5
            assert physical[1, 0] == physical[0, 0]
            seen.append(True)
        out[:] = ah@physical
    adapter.original_joint_residual(
        q_working=q_true, physical_bq=b_q_phys,
        h_working_reader=lambda lo, hi, out: out.__setitem__(slice(None), bank[:, lo:hi]),
        original_ah_from_working=precision_callback,
        q_residual=np.empty_like(q_true), q_work=np.empty_like(q_true),
        h_in=np.empty((n, 8)), h_work=np.empty((n, 8)), h_rhs=np.empty((n, 8)))
    assert seen


def test_alias_and_binding_fail_closed():
    class Fit:
        nodes, width, G = 2, 8, 1.
    class QOp:
        n = 2
        observation = type('Obs', (), {'n_nodes': 2, 'H': 8, 'known_mass': 2.})()
    import pytest
    with pytest.raises(ValueError, match='original G'):
        JointComponentAdapters(Fit(), QOp(), np.empty((2, 8)), np.empty((64, 8, 64)))

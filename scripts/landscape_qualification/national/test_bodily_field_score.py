"""Independent dense per-cell quadrature of saved original H/Q objective."""
import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_attachment_moments import basis_moments
from scripts.landscape_qualification.national.bodily_field_score import (
    FieldScoreAccumulator, score_scalar_h_projection, weighted_score_sums)


def fixture():
    rng = np.random.default_rng(20270102)
    n, width = 4, 3
    h = rng.normal(size=(n, width))
    q = np.zeros((n, 64)); q[:, :2] = rng.normal(size=(n, 2))
    b = np.zeros((64, width, 64))
    b[0, :, :2] = rng.normal(size=(width, 2))
    b[1] = -b[0]  # Capture 0 has Bbar=0 but positive E[B.T B].
    b[2, :, :2] = 2.3*rng.normal(size=(width, 2))
    cells = np.zeros((2, 64)); cells[0, :2] = [.5, .5]; cells[1, :3] = [.5, .2, .3]
    ycell = np.zeros((2, 64, width)); ycell[:, :3] = rng.normal(size=(2, 3, width))
    htarget = np.einsum('ic,ich->ih', cells, ycell)
    qtarget = np.einsum('ic,chq,ich->iq', cells, b, ycell)
    d1 = np.einsum('ic,ich,ich->i', cells, ycell, ycell)
    # Capture 0 has two separate physical intervals/candidates; capture 1 is
    # an atomic position. Preserve candidate-specific weights and second terms.
    candidates = [(0, 0, 1, 0., 1., .25),
                  (0, 2, 3, .2, .8, .75),
                  (1, 1, 2, .3, .3, 1.)]
    first, second = [], []
    for _, _, _, lo, hi, weight in candidates:
        m = basis_moments(lo, hi)
        first.append(np.array(m[:2]) * weight)
        second.append(np.array(m[2:]) * weight)
    chunk = dict(candidate_ptr=np.array([0, 2, 3], np.int64),
                 u=np.array([c[1] for c in candidates], np.int32),
                 v=np.array([c[2] for c in candidates], np.int32),
                 first=np.array(first), second=np.array(second), cells=cells)
    return chunk, candidates, h, q, b, ycell, htarget, qtarget, d1


class FieldScoreTest(unittest.TestCase):
    def test_expected_full_joint_loss_matches_dense_candidate_integrals(self):
        chunk, candidates, h, q, b, ycell, htarget, qtarget, d1 = fixture()
        acc = FieldScoreAccumulator(chunk, d1, q, qtarget, h_width=3, candidate_tile=1)
        acc.add_block(0, h[:, :2], htarget[:, :2], b[:, :2, :])
        acc.add_block(2, h[:, 2:], htarget[:, 2:], b[:, 2:, :])
        actual = acc.finish()
        self.assertEqual(actual['model'], 'original_H_Q_cell_quadratic')
        x, w = np.polynomial.legendre.leggauss(8)
        oracle = np.zeros(2)
        for row, u, v, lo, hi, weight in candidates:
            ts = [lo] if lo == hi else lo+(x+1)*(hi-lo)/2
            ws = [1.] if lo == hi else w/2
            for t, wi in zip(ts, ws):
                ht = (1-t)*h[u]+t*h[v]
                qt = (1-t)*q[u]+t*q[v]
                for c in (0, 1, 2):
                    field = ht+b[c]@qt
                    oracle[row] += weight*wi*chunk['cells'][row, c]*sum((ycell[row,c]-field)**2)
        np.testing.assert_allclose(actual['expected_loss'], oracle, rtol=0, atol=2e-14)
        self.assertGreater(actual['q_quadratic'][0], .01)
        np.testing.assert_allclose(np.einsum('c,chq->hq',chunk['cells'][0],b),0.,atol=0.)
        wrong_mean_B_quad = 0.  # The diagnosed prior formula would omit this positive term.
        self.assertGreater(actual['q_quadratic'][0]-wrong_mean_B_quad,.01)

    def test_scalar_h_only_is_distinct_and_block_order_fails_closed(self):
        chunk, candidates, h, q, b, ycell, htarget, qtarget, d1 = fixture()
        scalar = score_scalar_h_projection(chunk, h[:, 0].copy(), htarget[:, 0].copy(),
                                           candidate_tile=1)
        self.assertEqual(scalar['model'], 'scalar_H_projection_only')
        x, w = np.polynomial.legendre.leggauss(8)
        oracle = np.zeros(2)
        for row, u, v, lo, hi, weight in candidates:
            ts = [lo] if lo == hi else lo+(x+1)*(hi-lo)/2
            ws = [1.] if lo == hi else w/2
            for t, wi in zip(ts, ws):
                oracle[row] += weight*wi*(htarget[row, 0]-(1-t)*h[u, 0]-t*h[v, 0])**2
        np.testing.assert_allclose(scalar['expected_loss'], oracle, rtol=0, atol=1e-14)
        acc = FieldScoreAccumulator(chunk, d1, q, qtarget, h_width=3)
        with self.assertRaisesRegex(ValueError, 'column order'):
            acc.add_block(1, h[:, :2], htarget[:, :2], b[:, :2])
        with self.assertRaisesRegex(ValueError, 'incomplete H width'):
            acc.finish()

    def test_bad_original_moment_mass_and_missing_B_rejected(self):
        chunk, _, h, q, b, ycell, htarget, qtarget, d1 = fixture()
        bad = dict(chunk, second=chunk['second'].copy())
        bad['second'][0, 0] *= .5
        with self.assertRaisesRegex(ValueError, 'moment mass'):
            FieldScoreAccumulator(bad, d1, q, qtarget, h_width=3)
        acc = FieldScoreAccumulator(chunk, d1, q, qtarget, h_width=3)
        with self.assertRaisesRegex(ValueError, 'frozen B block'):
            acc.add_block(0, h, htarget)

    def test_nonunit_cells_rejected_and_original_weighted_totals(self):
        chunk, _, h, q, b, ycell, htarget, qtarget, d1 = fixture()
        bad = dict(chunk, cells=chunk['cells'].copy())
        bad['cells'][0, 0] += 1e-7
        with self.assertRaisesRegex(ValueError, 'invalid original'):
            FieldScoreAccumulator(bad, d1, q, qtarget, h_width=3)
        loss = np.array([2., 7., 999.])
        weights = np.array([1., 3., 5.])
        delta = np.array([.5, 2., 0.])
        one = weighted_score_sums(loss[:1], weights[:1], delta[:1])
        two = weighted_score_sums(loss[1:], weights[1:], delta[1:])
        self.assertEqual(one['weighted_loss_sum'] + two['weighted_loss_sum'], 43.)
        self.assertEqual(one['weight_sum'] + two['weight_sum'], 6.5)


if __name__ == '__main__':
    unittest.main()

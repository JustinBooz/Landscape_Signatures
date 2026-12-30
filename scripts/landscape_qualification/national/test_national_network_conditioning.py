"""Independent small-network and aggregation oracles; no scientific outcomes."""
import unittest
from types import SimpleNamespace
import numpy as np
try:
    from .national_network_conditioning import NationalConditioner, DTYPE, distances_from_search, weighted_moments, streaming_contexts
except ImportError:
    from national_network_conditioning import NationalConditioner, DTYPE, distances_from_search, weighted_moments, streaming_contexts


class FakeStore:
    axes = 3
    model = 'fixture'
    def __init__(self, allowed):
        self.allowed = set(allowed)
        self.reads = []
    def scores(self, ids):
        if not set(ids).issubset(self.allowed):
            raise PermissionError('Protected or wrong-partition row')
        self.reads.extend(ids.tolist())
        return np.array([[i, 2*i, -i] for i in ids], np.float32).reshape(-1, 3)


class ConditioningTests(unittest.TestCase):
    def test_direct_edge_and_one_way(self):
        # 100m forward-only source edge; its midpoint may be closer than endpoints.
        edges = np.array([(100., 1), (20., 0), (20., 2)],
                         dtype=[('length_m', 'f8'), ('direction', 'u1')])
        graph = SimpleNamespace(edges=edges)
        search = dict(edge_index=np.array([0, 1, 2]), to_u_m=np.array([np.inf, 50., np.inf]),
                      to_v_m=np.array([50., 70., 80.]), source_edge=0, source_measure_m=50.)
        result = distances_from_search(graph, search, np.array([0, 0, 1, 2]), np.array([60., 40., 5., 10.]))
        np.testing.assert_array_equal(result, [10., np.inf, 55., 90.])
        with self.assertRaises(ValueError):
            distances_from_search(graph, search, np.array([-1]), np.array([0.]))

    def test_weighted_moments_direct_oracle(self):
        x = np.array([[1e6, 2.], [1e6+2, 4.], [1e6+4, 0.]], np.float32)
        mean, variance, ess = weighted_moments(x, [1, 2, 1])
        np.testing.assert_allclose(mean, [1e6+2, 2.5])
        np.testing.assert_allclose(variance, [2., 2.75])
        self.assertAlmostEqual(ess, 16/6)
        empty = weighted_moments(np.empty((0, 3)), np.empty(0))
        self.assertTrue(np.isnan(empty[0]).all())
        self.assertEqual(empty[2], 0)

    def test_streaming_moments_across_unequal_batches(self):
        ids = np.arange(1, 18)
        distances = np.linspace(0, 80, 17)
        radii = np.array([10., 30., 80.])
        for kernel in ('uniform', 'triangular'):
            store = FakeStore(ids)
            means, variance, shells, ess = streaming_contexts(store, ids, distances, radii, kernel, batch_size=3)
            full = FakeStore(ids).scores(ids).astype(np.float64)
            for i, radius in enumerate(radii):
                w = (distances <= radius).astype(float)
                if kernel == 'triangular': w *= np.maximum(0, 1-distances/radius)
                expected = np.average(full, axis=0, weights=w)
                np.testing.assert_allclose(means[i], expected, rtol=1e-14)
                np.testing.assert_allclose(variance[i], np.average((full-expected)**2, axis=0, weights=w), rtol=1e-14)
                self.assertAlmostEqual(ess[i], w.sum()**2/(w@w))
                mask = distances <= radius
                if i: mask &= distances > radii[i-1]
                np.testing.assert_allclose(shells[i], full[mask].mean(axis=0), rtol=1e-14)
            self.assertEqual(store.reads, ids.tolist())

    def fixture(self):
        # All four positions are on a bidirectional100m edge. ID1 fit self;
        # ID2fit donor; ID3selection cannot donate; ID4test cannot be queried.
        c = NationalConditioner.__new__(NationalConditioner)
        c.binding = {'fixture': True}
        c.ids = np.array([1, 2, 3, 4])
        c.catalog = dict(capture_id=c.ids, capture_track=np.array([0, 0, 1, 3]),
            score_access=np.array([1, 1, 1, 0], bool), fit_context_access=np.array([1, 1, 0, 0], bool),
            capture_e=np.array([0., 10., 15., 20.]), capture_n=np.zeros(4),
            group_id=c.ids, source_code=np.array([0, 3, 0, 0]), year=np.array([2020]*4),
            season=np.array([1]*4), complete_four_supported=np.array([1, 0, 1, 1], bool))
        a = np.zeros(4, DTYPE);a['edge_index'] = 0;a['status'] = 1
        a['measure_m'] = c.catalog['capture_e']
        c.attachments = {'public': a};c.edge_ptr = {'public': np.array([0, 4])}
        c.edge_rows = {'public': np.arange(4)}
        c.store = FakeStore([1, 2, 3]);c.donor_store = FakeStore([1, 2])
        c.identity_representative = c.ids.copy();c.donor_eligible = c.catalog['fit_context_access'].copy()
        def neighbors(edge, measure, radius, mode):
            return dict(edge_index=np.array([0]), to_u_m=np.array([measure]), to_v_m=np.array([100-measure]),
                source_edge=0, source_measure_m=measure, settled_nodes=1, status='radius_censored')
        c.graph = SimpleNamespace(edges=np.array([(100., 0)], dtype=[('length_m', 'f8'), ('direction', 'u1')]),
                                  neighbors=neighbors)
        return c

    def test_partition_self_support_and_local_parity(self):
        c = self.fixture()
        r = c.query(capture_id=1, radii=[5, 20])
        np.testing.assert_array_equal(r['local_score'], [1, 2, -1])
        self.assertEqual(r['local_score'].dtype, np.float32)
        self.assertTrue(np.isnan(r['context_mean'][0]).all())
        np.testing.assert_array_equal(r['context_mean'][1], [2, 4, -2])
        np.testing.assert_array_equal(r['local_minus_context'][1], [-1, -2, 1])
        self.assertEqual(c.donor_store.reads, [2])
        self.assertEqual(r['metadata']['contexts'][1]['capture_count'], 1)
        self.assertEqual(r['metadata']['contexts'][1]['complete_four_count'], 0)
        self.assertEqual(r['context_mean'].dtype, np.float64)
        before = c.store.reads.copy()
        with self.assertRaises(PermissionError):c.query(capture_id=4)
        self.assertEqual(c.store.reads, before)
        complete = c.query(capture_id=1, radii=[20], complete_four_only=True)
        self.assertEqual(complete['metadata']['context_status'], 'no_fit_donors_within_radius')

    def test_unattached_local_is_not_lost(self):
        c = self.fixture();c.attachments['public']['status'][0] = 2
        result = c.query(capture_id=1)
        np.testing.assert_array_equal(result['local_score'], [1, 2, -1])
        self.assertEqual(result['metadata']['context_status'], 'unsupported_attachment')
        self.assertEqual(c.donor_store.reads, [])


if __name__ == '__main__':unittest.main()

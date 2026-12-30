"""Independent adversarial checks for the national conditioning integration."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    from .national_network_conditioning import NationalConditioner, DTYPE, read_query, write_query
    from . import national_conditioning_panel as panel
except ImportError:
    from national_network_conditioning import NationalConditioner, DTYPE, read_query, write_query
    import national_conditioning_panel as panel


class GuardedStore:
    axes = 2
    model = 'fixture'
    def __init__(self, allowed):
        self.allowed = set(allowed)
        self.reads = []
    def scores(self, ids):
        if not set(ids).issubset(self.allowed):
            raise PermissionError('not allowed')
        self.reads.extend(int(x) for x in ids)
        return np.array([[float(x), float(x)+1] for x in ids], np.float32)


def edge_fixture():
    c = NationalConditioner.__new__(NationalConditioner)
    c.ids = np.array([10, 20, 30, 40], np.int64)
    c.catalog = dict(capture_id=c.ids, capture_track=np.array([0, 0, 1, 3]),
                     score_access=np.array([1, 1, 1, 0], bool),
                     fit_context_access=np.array([1, 1, 0, 0], bool),
                     capture_e=np.array([0., 20., 10., 15.]), capture_n=np.zeros(4),
                     group_id=np.array([1, 2, 3, 4]), source_code=np.zeros(4, np.int8),
                     year=np.full(4, 2020), season=np.zeros(4, np.int8),
                     complete_four_supported=np.ones(4, bool))
    attachment = np.zeros(4, DTYPE)
    attachment['edge_index'] = 0
    attachment['status'] = 1
    attachment['measure_m'] = c.catalog['capture_e']
    c.attachments = {'public': attachment}
    c.edge_rows = {'public': np.arange(4, dtype=np.int32)}
    c.edge_ptr = {'public': np.array([0, 4], np.int64)}
    c.identity_representative = c.ids.copy()
    c.donor_eligible = c.catalog['fit_context_access'].copy()
    c.binding = {'fixture': 'review'}
    c.store = GuardedStore([10, 20, 30])
    c.donor_store = GuardedStore([10, 20])
    def neighbors(edge, measure, radius, mode):
        return dict(edge_index=np.array([0]), to_u_m=np.array([measure]),
                    to_v_m=np.array([100.-measure]), source_edge=0,
                    source_measure_m=measure, settled_nodes=2, status='radius_censored')
    c.graph = SimpleNamespace(edges=np.array([(100., 0)],
            dtype=[('length_m', 'f8'), ('direction', 'u1')]), neighbors=neighbors)
    return c


class ReviewTests(unittest.TestCase):
    def test_triangular_boundary_reports_no_positive_weight_context(self):
        c = edge_fixture()
        result = c.query(capture_id=10, radii=[20.], kernel='triangular')
        self.assertEqual(c.donor_store.reads, [20])
        self.assertTrue(np.isnan(result['context_mean']).all())
        self.assertEqual(result['metadata']['contexts'][0]['capture_count'], 0)
        self.assertEqual(result['metadata']['context_status'], 'no_fit_donors_within_radius')

    def test_panel_rejects_unbound_stale_query(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / 'panel'
            queries = out / 'queries'
            queries.mkdir(parents=True)
            selected = {'selected_capture_ids': [10], 'dense_capture_ids': [10],
                        'radii_m': [50, 100, 250, 500, 1000]}
            (out / 'selection.json').write_text(json.dumps(selected))
            stale = {'capture_id': 999, 'input_binding': {'fixture': 'review'},
                     'elapsed_seconds': 0.01,
                     'local_score_unchanged': True,
                     'contexts': [{'capture_count': 1} for _ in range(5)]}
            (queries / '10.json').write_text(json.dumps(stale))
            (queries / '10.npz').write_bytes(b'stale and unreadable')
            (out / 'dense_3200m.json').write_text('{}')
            for name in ('strict', 'complete_four', 'triangular', 'separate_group'):
                (out / f'sensitivity_{name}.json').write_text('{}')
            class FakeConditioner:
                calls = 0
                binding = {'fixture': 'review'}
                def __init__(self, root): pass
                def query(self, **kwargs):
                    FakeConditioner.calls += 1
                    raise AssertionError('stale output was reused without a query')
            with patch.object(panel, 'NationalConditioner', FakeConditioner), \
                 patch.object(panel, 'select_panel', return_value=selected), \
                 patch.object(panel, 'render'):
                with self.assertRaisesRegex(ValueError, 'identity/configuration'):
                    panel.run(root)
            self.assertEqual(FakeConditioner.calls, 0)
            self.assertEqual(json.loads((queries / '10.json').read_text())['capture_id'], 999)

    def test_query_roundtrip_and_corrupt_payload_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            prefix = Path(temporary) / 'query'
            radii = [50., 100.]
            metadata = dict(capture_id=10, input_binding={'fixture': 'review'},
                            radii_m=radii, mode='public', kernel='uniform',
                            complete_four_only=False, exclude_same_group=False,
                            axes=2, local_score_unchanged=True)
            result = dict(metadata=metadata, local_score=np.array([1, 2], np.float32),
                          context_mean=np.ones((2, 2), np.float64),
                          context_variance=np.zeros((2, 2), np.float64),
                          shell_mean=np.ones((2, 2), np.float64),
                          local_minus_context=np.zeros((2, 2), np.float64))
            write_query(result, prefix)
            record = read_query(prefix, expected_capture_id=10, binding={'fixture': 'review'}, radii=radii)
            self.assertEqual(record['capture_id'], 10)
            self.assertEqual(record['payload']['bytes'], prefix.with_suffix('.npz').stat().st_size)
            with prefix.with_suffix('.npz').open('ab') as stream:
                stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'payload differs'):
                read_query(prefix, expected_capture_id=10, binding={'fixture': 'review'}, radii=radii)


if __name__ == '__main__':
    unittest.main()

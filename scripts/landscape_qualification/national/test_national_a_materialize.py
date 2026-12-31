"""Small generated checks for the new Package A materialization path."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from . import national_a_materialize as m
except ImportError:
    import national_a_materialize as m


class FakeContexts:
    def __init__(self):
        self.ids = np.r_[np.arange(1, 9), np.arange(100, 108)].astype(np.int64)
        self.catalog = dict(
            group_id=np.r_[np.repeat(10, 4), np.repeat(20, 4), np.arange(100, 108)],
            capture_e=np.arange(16, dtype=float), capture_n=np.arange(16, dtype=float),
            source_code=np.r_[np.repeat(0, 4), np.repeat(1, 4), np.zeros(8, int)],
            capture_track=np.r_[np.zeros(8, int), np.ones(8, int)],
            score_access=np.ones(16, bool), complete_four_supported=np.ones(16, bool),
            year=np.r_[[-1, 2020, 2020, 2020], [2021]*4, [2022]*8],
            season=np.r_[np.zeros(4, int), np.ones(4, int), np.zeros(8, int)])
        self.donor_eligible = np.r_[np.ones(8, bool), np.zeros(8, bool)]
        self.identity_has_protected_test = np.zeros(16, bool)
        self.group_has_protected_test = np.zeros(16, bool)
        self.attachments = {'public': np.zeros(16, dtype=[('status', 'i1')])}
        self.attachments['public']['status'] = 1

    def route(self, capture_id, **kwargs):
        return dict(catalog_row=int(np.searchsorted(self.ids, capture_id)),
                    donor_catalog_rows=np.arange(8, dtype=np.int32),
                    donor_capture_ids=self.ids[:8],
                    donor_distance_m=np.arange(8, dtype=float) + 10,
                    same_group_candidate_counts=np.zeros(4, np.int64),
                    source_offset_m=1.25)


class NationalAMaterializeTest(unittest.TestCase):
    def test_roster_and_exact_full_donor_moments(self):
        c = FakeContexts()
        bank = np.arange(8 * m.AXES, dtype=np.float32).reshape(8, m.AXES) / 13
        local, anchors = m.rosters(c)
        self.assertEqual(local.tolist(), list(range(16)))
        self.assertEqual(anchors.tolist(), list(range(16)))
        result = m._one(c, c.ids[:8], bank, 100)
        weights = np.full(8, 1/8, np.float64)
        expected = np.sum(bank.astype(np.float64) * weights[:, None], axis=0)
        variance = np.sum(weights * np.sum((bank.astype(np.float64)-expected)**2, axis=1))
        np.testing.assert_allclose(result['mean'], np.tile(expected, (4, 1)), rtol=0, atol=1e-10)
        np.testing.assert_allclose(result['trace_variance'], variance, rtol=1e-13, atol=1e-7)
        self.assertEqual(result['donor_count'].tolist(), [8]*4)
        self.assertEqual(result['group_count'].tolist(), [2]*4)
        self.assertEqual(result['year_unknown_count'].tolist(), [1]*4)
        self.assertEqual(result['year_min'].tolist(), [2020]*4)
        np.testing.assert_allclose(result['source_weight_mass'], [[.5, .5, 0, 0]]*4)
        self.assertTrue(result['draw_500_exact'])
        self.assertEqual(set(result['draw_500_id'][:8]), set(c.ids[:8]))
        np.testing.assert_allclose(result['draw_500_weight'][:8], 1/8)

    def test_protected_and_unsupported(self):
        c = FakeContexts()
        c.catalog['capture_track'][9] = 3
        c.catalog['score_access'][9] = False
        c.identity_has_protected_test[10] = True
        local, anchors = m.rosters(c)
        self.assertNotIn(9, local)
        self.assertNotIn(10, anchors)
        c.route = lambda capture_id, **kwargs: dict(catalog_row=8,
            donor_catalog_rows=np.arange(3, dtype=np.int32), donor_capture_ids=c.ids[:3],
            donor_distance_m=np.ones(3), same_group_candidate_counts=np.zeros(4, np.int64),
            source_offset_m=0.)
        bank = np.zeros((8, m.AXES), np.float32)
        result = m._one(c, c.ids[:8], bank, 100)
        self.assertFalse(result['supported'].any())
        self.assertTrue(np.isnan(result['mean']).all())
        self.assertTrue(np.isnan(result['source_weight_mass']).all())

    def test_fixture_resume_and_binding_refusal(self):
        c = FakeContexts()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'materialized'; out.mkdir()
            (out / 'binding.json').write_text(json.dumps({'test': 1}))
            bank = np.zeros((8, m.AXES), np.float32)
            bank[:, 0] = np.arange(8)
            m._WORK = dict(c=c, out=out, bank_ids=c.ids[:8], bank=bank, anchors=c.ids[8:])
            task = (0, 0, 8, c.ids[8:])
            first = m._chunk(task)
            second = m._chunk(task)
            self.assertEqual(first, second)
            self.assertEqual(first['rows'], 8)
            with np.load(out.parent / 'code_check/fixture/chunk_000000.npz') as packet:
                self.assertEqual(packet['mean'].shape, (8, 4, m.AXES))
                self.assertTrue(np.isfinite(packet['mean']).all())
            (out / 'binding.json').write_text(json.dumps({'test': 2}))
            with self.assertRaises(ValueError):
                m._chunk(task)


if __name__ == '__main__':
    unittest.main()

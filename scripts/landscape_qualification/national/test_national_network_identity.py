"""Small independent exact-image and protected-donor identity checks."""
import unittest

import pyarrow as pa

try:
    from .national_network_identity import build_identity
except ImportError:
    from national_network_identity import build_identity


def fixture():
    ids = [0, 1, 2, 3, 4]
    code = [0, 0, 1, 2, 3]
    group = [10, 10, 20, 21, 30]
    track = [0, 3, 0, 1, 0]
    catalog = pa.table(dict(capture_id=ids, source_code=code, group_id=group,
                            capture_track=track, score_access=[True, False, True, True, True],
                            fit_context_access=[True, False, True, False, True]))
    source = pa.table(dict(capture_id=ids, source_code=code, group_id=group,
                           capture_track=track,
                           capture_key=['google:a', 'google:a', 'mapillary:x',
                                        'mapillary:y', 'apple:z']))
    return catalog, source


class IdentityTests(unittest.TestCase):
    def test_exact_alias_test_exclusion_and_distinct_mapillary_frames(self):
        catalog, source = fixture()
        output, counts = build_identity(catalog, source)
        d = output.to_pydict()
        self.assertEqual(d['identity_representative_capture_id'], [0, 0, 2, 3, 4])
        self.assertEqual(d['identity_member_count'], [2, 2, 1, 1, 1])
        self.assertEqual(d['identity_has_protected_test'], [True, True, False, False, False])
        self.assertEqual(d['donor_fit_eligible'], [False, False, True, False, True])
        self.assertEqual(counts['non_test_rows_in_test_identity'], 1)
        self.assertEqual(counts['non_test_rows_in_test_dependence_group'], 1)

    def test_catalog_track_mismatch_refused(self):
        catalog, source = fixture()
        bad = source.set_column(3, 'capture_track', pa.array([0, 0, 0, 1, 0]))
        with self.assertRaisesRegex(ValueError, 'capture_track'):
            build_identity(catalog, bad)

    def test_source_family_prefix_refused(self):
        catalog, source = fixture()
        bad = source.set_column(4, 'capture_key', pa.array(['google:a', 'google:a',
                                                           'google:x', 'mapillary:y', 'apple:z']))
        with self.assertRaisesRegex(ValueError, 'prefix'):
            build_identity(catalog, bad)


if __name__ == '__main__':
    unittest.main()

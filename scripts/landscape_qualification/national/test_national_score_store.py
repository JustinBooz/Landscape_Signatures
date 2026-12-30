"""Small source-format checks without national score-array scans."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from .national_score_store import NationalScoreStore
except ImportError:
    from national_score_store import NationalScoreStore


def fixture(directory, *, wrong_model=False, wrong_dtype=False):
    p = Path(directory)
    shards = []
    for bucket, ids in enumerate(([0, 4], [1, 3])):
        packet = p / f'captures_{bucket:03d}.npz'
        mean = packet.with_suffix('.mean.npy')
        vals = np.arange(len(ids)*4, dtype=np.float32).reshape(len(ids), 4)+bucket*20
        np.save(mean, vals.astype(np.float64) if wrong_dtype else vals)
        np.savez(packet, capture_id=np.array(ids, np.int64),
                 n_views=np.array([4, 1], np.int64),
                 mean_path=str(mean), variance_path=str(packet.with_suffix('.variance.npy')))
        shards.append(str(packet))
    score = dict(model='frozen-model', axes=4, captures=4, capture_shards=shards,
                 score_population='every supported canonical corpus view',
                 view_scores=dict(score='visual-only; no coordinates/captions/neighbors at inference',dtype='float16'))
    places = dict(model='different-model' if wrong_model else 'frozen-model', axes=4,
                  observed_shards=shards, place_predictions=[str(p/'captures_000.place.npz')])
    sp, pp = p/'scores.json', p/'places.json'
    sp.write_text(json.dumps(score)); pp.write_text(json.dumps(places))
    return sp, pp


class NationalScoreStoreTests(unittest.TestCase):
    def test_exact_modulo_lookup_and_source_precision(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp = fixture(d)
            store = NationalScoreStore(sp, pp, eligible_capture_ids=[0, 1, 3, 4],
                                       expected_axes=4, shard_count=2, expected_model="frozen-model")
            out = store.get(np.array([3, 0, 3, 4], np.int64))
            self.assertEqual(out['scores'].dtype, np.float32)
            self.assertEqual(out['scores'].shape, (4, 4))
            np.testing.assert_array_equal(out['scores'][0], [24, 25, 26, 27])
            np.testing.assert_array_equal(out['scores'][1], [0, 1, 2, 3])
            np.testing.assert_array_equal(out['scores'][2], out['scores'][0])
            np.testing.assert_array_equal(out['n_views'], [1, 4, 1, 1])
            self.assertTrue(out['found'].all())
            np.testing.assert_array_equal(store.scores([3, 0]), out['scores'][:2])
            self.assertEqual(store.verify_id_metadata()['captures'], 4)

    def test_missing_unsupported_and_wrong_ids(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp = fixture(d)
            store = NationalScoreStore(sp, pp, eligible_capture_ids=[0, 1, 2, 3, 4],
                                       expected_axes=4, shard_count=2, expected_model="frozen-model")
            with self.assertRaises(KeyError):
                store.get([2])  # absent/unsupported source ID
            with self.assertRaises(PermissionError):
                store.get([-1])
            out = store.get([2, 1], missing='nan')
            np.testing.assert_array_equal(out['found'], [False, True])
            self.assertTrue(np.isnan(out['scores'][0]).all())
            self.assertEqual(out['n_views'][0], 0)

    def test_manifest_identity_and_dtype_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp = fixture(d, wrong_model=True)
            with self.assertRaises(ValueError):
                NationalScoreStore(sp, pp, eligible_capture_ids=[0], expected_axes=4, shard_count=2, expected_model="frozen-model")
        with tempfile.TemporaryDirectory() as d:
            sp, pp = fixture(d, wrong_dtype=True)
            store = NationalScoreStore(sp, pp, eligible_capture_ids=[0],
                                       expected_axes=4, shard_count=2, expected_model="frozen-model")
            with self.assertRaises(ValueError):
                store.get([0])

    def test_unauthorized_batch_fails_before_any_score_read(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp = fixture(d)
            store = NationalScoreStore(sp, pp, eligible_capture_ids=[0, 1, 4],
                                       expected_axes=4, shard_count=2, expected_model="frozen-model")
            for missing in ('raise', 'nan'):
                with self.assertRaises(PermissionError):
                    store.get([0, 3], missing=missing)
                self.assertEqual(store._cache, {})
            with self.assertRaises(TypeError):
                NationalScoreStore(sp, pp, expected_axes=4, shard_count=2, expected_model="frozen-model")


if __name__ == '__main__':
    unittest.main()

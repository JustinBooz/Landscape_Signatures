"""Known-answer geographic-query checks; no visual encoder or national fit."""
from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import shapely
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from bidirectional_model.model import MDNParams
from scripts.one_off.plonk_localizability_density_20261012 import log_prob, scale_covariance

MODULE = Path(__file__).resolve().parents[1] / 'geolocation.py'
spec = importlib.util.spec_from_file_location('geographic_query_contract_target', MODULE)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


class GeographicContracts(unittest.TestCase):
    def predictor(self, points):
        predictor = G.GeographicPredictor.__new__(G.GeographicPredictor)
        predictor.binding_sha256 = 'fixture-A'
        predictor.provenance = {'model': G.MODEL}
        predictor.calibration = {'improvement_claimed': False}
        predictor.temperature = 1.
        predictor.lock = threading.Lock()
        predictor.cities = []
        predictor.polygon = shapely.box(2500000, 1100000, 2600000, 1200000)
        self.seen = []
        def model(scores):
            self.seen.append(scores.clone())
            return MDNParams(torch.zeros(1, 1),
                             torch.tensor([[[-1.1, -.4]]]),
                             torch.eye(2).reshape(1, 1, 2, 2))
        predictor.model = model
        predictor.scale_covariance = scale_covariance
        predictor.log_prob = log_prob
        predictor.sample = lambda params, draws, generator: torch.from_numpy(
            ((np.asarray(points, np.float64) - G.CENTER) / G.SCALE)[None])
        return predictor

    def test_polygon_rejection_conserves_every_conditional_draw_and_denominator(self):
        # Four equally frequent masses, one outside the declared country.
        points = np.repeat([[2510123., 1110456.], [2530456., 1130789.],
                            [2580321., 1180654.], [2700000., 1300000.]], 1024, axis=0)
        predictor = self.predictor(points)
        with patch.object(G, 'DRAWS', len(points)):
            got = predictor.predict(np.arange(2112) * .001)
        self.assertEqual(got['status'], 'available')
        self.assertEqual(got['sampling']['accepted'], 3072)
        self.assertEqual(got['sampling']['rejected'], 1024)
        self.assertEqual(got['sampling']['conditional_denominator'], 3072)
        self.assertEqual(sum(x['draws'] for x in got['raster']['items']), 3072)
        self.assertAlmostEqual(sum(x['mass'] for x in got['raster']['items']), 1.)
        self.assertTrue(all(x['mass'] == 1 / 3 for x in got['regions']))
        self.assertAlmostEqual(got['regions'][0]['mc_se'], math.sqrt((1 / 3) * (2 / 3) / 3072))
        self.assertEqual(got['regions'][0]['bbox'], [2500000, 1100000, 2525000, 1125000])
        for item in got['regions']:
            self.assertTrue(shapely.intersects_xy(predictor.polygon, item['e'], item['n']))
        # The head receives the original coordinate order, no normalization,
        # coordinate truncation or rearrangement by the consumer.
        np.testing.assert_array_equal(self.seen[0].numpy()[0],
                                      (np.arange(2112) * .001).astype(np.float32))

    def test_no_region_restriction_discards_low_mass_alternatives_from_raster(self):
        points = np.concatenate([
            np.tile([2501000 + (i % 4) * 25000, 1101000 + (i // 4) * 25000], (600 - i * 20, 1))
            for i in range(7)
        ])
        predictor = self.predictor(points)
        with patch.object(G, 'DRAWS', len(points)):
            result = predictor.predict(np.zeros(2112))
        self.assertEqual(len(result['regions']), 5)
        self.assertEqual(len(result['raster']['items']), 7)
        self.assertGreater(result['other_region_mass'], 0)
        self.assertAlmostEqual(sum(x['mass'] for x in result['raster']['items']), 1)
        self.assertAlmostEqual(sum(x['mass'] for x in result['regions']) + result['other_region_mass'], 1)
        boxes = [r['bbox'] for r in result['regions']]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                self.assertTrue(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    def test_inadequate_inside_support_is_unavailable_without_invented_location(self):
        points = np.tile([2510000., 1110000.], (G.MIN_ACCEPTED - 1, 1))
        predictor = self.predictor(points)
        with patch.object(G, 'DRAWS', len(points)):
            got = predictor.predict(np.zeros(2112))
        self.assertEqual(got['status'], 'unavailable')
        self.assertNotIn('regions', got)
        self.assertNotIn('raster', got)

    def test_bad_scores_fail_before_model_or_sampler(self):
        predictor = self.predictor(np.zeros((0, 2)))
        for q in (np.zeros(2111), np.full(2112, np.nan), np.full(2112, 1e300),
                  np.zeros((1, 2112))):
            with self.subTest(shape=q.shape):
                with self.assertRaises(ValueError):
                    predictor.predict(q)
        self.assertFalse(self.seen)

    def test_cache_identity_changes_with_exact_query_or_model_binding(self):
        points = np.tile([2510000., 1110000.], (2048, 1))
        predictor = self.predictor(points)
        with patch.object(G, 'DRAWS', len(points)):
            first = predictor.predict(np.zeros(2112))
            repeat = predictor.predict(np.zeros(2112))
            q = np.zeros(2112); q[-1] = 1e-10
            changed_query = predictor.predict(q)
            predictor.binding_sha256 = 'fixture-B'
            changed_binding = predictor.predict(np.zeros(2112))
        self.assertEqual(first['query_sha256'], repeat['query_sha256'])
        self.assertEqual(first['cache_key'], repeat['cache_key'])
        self.assertEqual(first['raster'], repeat['raster'])
        self.assertNotEqual(first['cache_key'], changed_query['cache_key'])
        self.assertNotEqual(first['cache_key'], changed_binding['cache_key'])

    def test_wrong_asset_hash_and_wrong_national_model_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'model'
            p.write_bytes(b'original')
            expected = G._sha(p)
            G._verify(p, expected)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'identity changed'):
                G._verify(p, expected)
        with patch.object(G, '_verify', side_effect=AssertionError('Must reject model before loading files')):
            with self.assertRaisesRegex(ValueError, 'different national model'):
                G.GeographicPredictor('wrong-model')

    def test_wrong_prepared_representation_is_rejected(self):
        inputs = dict(model=G.MODEL, axes=2112,
                      predictors='all 2112 observed raw unwhitened signed coordinates only')
        prepared = dict(model=G.MODEL, axes=2112, complete=True, identity_hash='same')
        frozen = dict(binding=dict(representation_axes=2112, prepared_identity='same'),
                      chosen_model_state_sha256={'conditional': G.STATE_SHA256},
                      choices={'conditional': {'components': 128, 'temperature': 1.0}})
        summary = dict(model_choices=copy.deepcopy(frozen['choices']))
        G._validate_binding(inputs, prepared, frozen, summary)
        for change in (dict(axes=2048), dict(model='different'),
                       dict(predictors='unrotated content and configuration')):
            with self.assertRaises(ValueError):
                G._validate_binding(dict(inputs, **change), prepared, frozen, summary)

    def test_settlement_orientation_does_not_claim_a_predicted_town(self):
        box = [2500000, 1100000, 2525000, 1125000]
        inside = {'name': 'Inside', 'center_e_km': 2510., 'center_n_km': 1110.}
        boundary = {'name': 'East', 'center_e_km': 2525., 'center_n_km': 1112.5}
        result = G._settlement_orientation(box, [inside, boundary])
        self.assertEqual(result['label'], 'Near Inside')
        self.assertTrue(result['anchor_inside_square'])
        result = G._settlement_orientation(box, [boundary])
        self.assertEqual(result['label'], '13 km west of East')
        self.assertFalse(result['anchor_inside_square'])
        self.assertIn('not a predicted town', result['qualification'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

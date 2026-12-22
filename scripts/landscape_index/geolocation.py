"""Read-only CPU inference from the frozen national conditional-geography head.

The one-kilometre raster and 25 km inquiry squares summarize sampled model mass.
They are display choices, not validated geographic accuracy or landscape regions.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[2]
FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
STATE_SHA256 = 'c8565dfdd37995759578d9c98a49e0c050ed8200b7b2ec3ed7dbe259bbeb3db3'
SCHEMA = 'national-geographic-query-v1'
AXES = 2112
DRAWS = 131072
MIN_ACCEPTED = 2048
CELL_M = 1000
REGION_M = 25000
REGION_LIMIT = 5
CENTER = np.array([2660000., 1190000.])
SCALE = 100000.
SETTLEMENTS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive/major_city_catalog.json'
SETTLEMENTS_SHA256 = 'e606e21ca38d695c3ca1ce2305506f727dd2556fd97f1804f9d7c59d4504433d'

FILE_HASHES = {
    'FROZEN_CHOICES.json': '7060410e78f88db18361834de5f12c3133054347ba013c372b44d437f41f298c',
    'SUMMARY.json': '78434fb7b623f91d883c166110a1d2b215833fd18e5ab6375e537a76dd5d88fa',
    'swiss_support.geojson': 'fe7a4b1a9ede485f3ef5ef68e035c447119311e6173732d552ecac265d1342f0',
    'PREPARED.json': '2a1c7382c77e0f3ebc2bcab9390a13cb2a415fad1fa0f1ad9a6c3979f6de7fc8',
    'INPUTS.json': 'ff970793cb7b929e870e1219d5aa713e10e1c4f93e88597c0af2d2b5e444be40',
    'FIT_PLAN.json': 'f867c5ecec53c6ca333610fb9cd0bb4e3b183ae0ad4b7b6b14c130a13d925c17',
    'models/conditional_128/best.pt': '9dd0adaa36c87ba1e3df507c6a02357f80a6af68a1641eef502c3a91a09c1967',
}
CODE_HASHES = {
    'scripts/one_off/plonk_localizability_density_20261012.py': '9c27bfd0828e971abb516f8c4699bd152e7ff82d609aeb5d1e8713970f42878d',
    'scripts/one_off/plonk_localizability_national_20261013.py': '5ab7952f37dbb97bc663ebacec6cb4e78616172183ad33804de6d04d765d5810',
}

SCOPE = (
    'A frozen visual model predicts alternative locations conditional on the image being in Switzerland. '
    'It cannot detect whether an image was taken outside Switzerland. Model probability mass is not '
    'a calibrated confidence in the true location. The 1 km raster and fixed, nonoverlapping 25 km '
    'LV95 inquiry squares are display and search areas, not discovered landscape regions or an '
    'accuracy claim. The predictor was fitted and evaluated on capture-mean profiles; single-photo '
    'uploads, including their measured extraction discrepancy, have not received that validation. '
    'No accuracy improvement or model refitting is claimed.'
)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify(path, expected):
    if _sha(path) != expected:
        raise ValueError(f'Frozen geographic asset identity changed: {path}')


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _validate_binding(inputs, prepared, frozen, summary):
    if (inputs.get('model') != MODEL or prepared.get('model') != MODEL
            or inputs.get('axes') != AXES or prepared.get('axes') != AXES
            or not prepared.get('complete')
            or inputs.get('predictors') != 'all 2112 observed raw unwhitened signed coordinates only'
            or frozen['binding'].get('representation_axes') != AXES
            or frozen['binding'].get('prepared_identity') != prepared.get('identity_hash')
            or frozen['chosen_model_state_sha256'].get('conditional') != STATE_SHA256
            or frozen['choices']['conditional'] != {'components': 128, 'temperature': 1.0}
            or summary['model_choices']['conditional'] != frozen['choices']['conditional']):
        raise ValueError('National geographic input model or coordinate binding differs')


def _query(scores):
    values = np.asarray(scores, dtype='<f8')
    if values.shape != (AXES,) or not np.isfinite(values).all():
        raise ValueError('Geographic prediction requires exactly 2,112 finite national scores')
    # The original fitted head consumes float32. Reject overflow before inference.
    if np.max(np.abs(values)) > np.finfo(np.float32).max:
        raise ValueError('National geographic scores exceed model precision')
    values = np.ascontiguousarray(values)
    return values, hashlib.sha256(values.tobytes()).hexdigest()


def _bins(points, size):
    keys = np.floor(points / size).astype(np.int64)
    return np.unique(keys, axis=0, return_inverse=True, return_counts=True)


def _settlement_orientation(bbox, cities):
    e0, n0, e1, n1 = bbox
    fallback = dict(label=f'LV95 {e0:,} E / {n0:,} N',
                    qualification='Orientation only; this inquiry square is not a municipality.')
    if not cities:
        return fallback
    center = np.array([(e0 + e1) / 2, (n0 + n1) / 2])
    anchors = np.array([[c['center_e_km'] * 1000, c['center_n_km'] * 1000] for c in cities])
    distance = np.linalg.norm(anchors - center, axis=1)
    inside = ((anchors[:, 0] >= e0) & (anchors[:, 0] < e1) &
              (anchors[:, 1] >= n0) & (anchors[:, 1] < n1))
    eligible = np.flatnonzero(inside) if inside.any() else np.arange(len(cities))
    chosen = min(eligible, key=lambda i: (distance[i], cities[i]['name']))
    name = cities[chosen]['name']
    if inside[chosen]:
        label = f'Near {name}'
    else:
        delta = center - anchors[chosen]
        bearing = (math.degrees(math.atan2(delta[0], delta[1])) + 360) % 360
        direction = ['north', 'northeast', 'east', 'southeast', 'south',
                     'southwest', 'west', 'northwest'][int((bearing + 22.5) // 45) % 8]
        label = f'{int(math.floor(distance[chosen] / 1000 + .5))} km {direction} of {name}'
    return dict(label=label, settlement=name, anchor_inside_square=bool(inside[chosen]),
                tile_center_distance_km=float(distance[chosen] / 1000),
                qualification='Orientation from one of 55 cached official settlement anchors, not a complete gazetteer. '
                              'The inquiry square is not a municipality, and the label is not a predicted town.')


class GeographicPredictor:
    def __init__(self, model_id):
        if model_id != MODEL:
            raise ValueError('Geographic predictor belongs to a different national model')
        # Verify the pickle and scientific helper code before loading either.
        for name, digest in FILE_HASHES.items():
            _verify(FIT / name, digest)
        for name, digest in CODE_HASHES.items():
            _verify(ROOT / name, digest)
        read = lambda name: json.loads((FIT / name).read_text())
        inputs, prepared, frozen, summary = (read(name) for name in
            ('INPUTS.json', 'PREPARED.json', 'FROZEN_CHOICES.json', 'SUMMARY.json'))
        _validate_binding(inputs, prepared, frozen, summary)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import torch
        from scripts.one_off.plonk_localizability_national_20261013 import load_model
        from scripts.one_off.plonk_localizability_density_20261012 import (
            log_prob, sample, scale_covariance,
        )
        torch.set_num_threads(2)
        self.model, self.temperature, self.polygon, loaded = load_model(FIT)
        if loaded['state_sha256'] != STATE_SHA256:
            raise ValueError('Loaded geographic model state differs from certified state')
        self.sample = sample
        self.log_prob = log_prob
        self.scale_covariance = scale_covariance
        self.lock = threading.Lock()
        self.cities = []
        settlement_binding = None
        if SETTLEMENTS.is_file():
            _verify(SETTLEMENTS, SETTLEMENTS_SHA256)
            catalog = json.loads(SETTLEMENTS.read_text())
            self.cities = catalog['cities']
            if (len(self.cities) != 55 or any(not isinstance(c.get('name'), str) or not c['name']
                    or not np.isfinite([c['center_e_km'], c['center_n_km']]).all()
                    for c in self.cities)):
                raise ValueError('Cached settlement-orientation roster is invalid')
            settlement_binding = dict(path=str(SETTLEMENTS), sha256=SETTLEMENTS_SHA256,
                                      count=55, source=catalog['center_source'],
                                      scope='Orientation labels only; no names or coordinates enter the geographic predictor.')
        all_captures = summary['confirmation']['all_captures']
        self.calibration = {
            'confirmation_captures': int(all_captures['captures']),
            'nominal_90_region_observed_coverage': float(all_captures['credible_region_coverage']['0.9']),
            'nominal_95_region_observed_coverage': float(all_captures['credible_region_coverage']['0.95']),
            'median_effective_area_km2': float(all_captures['evaluable_subset_diagnostic']['median_effective_area_km2']),
            'mean_density_gain_over_image_free_prior_nats': float(all_captures['mean_density_gain_nats']),
            'scope': 'Held-out capture groups in sampled Swiss geography; independent-acquisition subset is Mapillary only. '
                     'The nominal 90% regions covered 83.981% of held-out locations. Single-photo upload location accuracy is unvalidated.',
            'point_distance_accuracy': 'Not established by this evaluation.',
            'improvement_claimed': False,
        }
        binding = {
            'schema': SCHEMA, 'model': MODEL, 'state_sha256': STATE_SHA256,
            'assets': FILE_HASHES, 'helpers': CODE_HASHES,
            'adapter_sha256': _sha(__file__), 'torch_version': torch.__version__,
            'draws': DRAWS, 'min_accepted': MIN_ACCEPTED, 'cell_m': CELL_M,
            'region_m': REGION_M, 'region_limit': REGION_LIMIT,
            'settlement_orientation': settlement_binding,
        }
        self.binding_sha256 = _json_sha(binding)
        self.provenance = dict(binding, binding_sha256=self.binding_sha256,
                               source_directory=str(FIT), crs='EPSG:2056',
                               input='All 2,112 raw rotated observed national scores; no coordinates or source labels as inputs.',
                               fitted_unit='Mean of supported views within each capture.',
                               support_area_km2=float(self.polygon.area / 1e6))

    def predict(self, scores):
        started = time.monotonic()
        values, query_sha = _query(scores)
        cache_key = _json_sha({'query_sha256': query_sha, 'binding_sha256': self.binding_sha256})
        seed = int(query_sha[:16], 16) % (2**63 - 1)
        base = dict(schema=SCHEMA, query_sha256=query_sha, cache_key=cache_key,
                    provenance=self.provenance, scope=SCOPE, calibration=self.calibration)
        import torch
        with self.lock, torch.inference_mode():
            params = self.scale_covariance(
                self.model(torch.from_numpy(values.astype(np.float32)).unsqueeze(0)),
                self.temperature)
            if not all(torch.isfinite(value).all() for value in
                       (params.logits, params.means, params.scale_tril)):
                return dict(base, status='unavailable', reason='The geographic model produced a nonfinite distribution.',
                            seconds=time.monotonic() - started)
            normalized = self.sample(params, DRAWS, generator=torch.Generator(device='cpu').manual_seed(seed))
            # Transform in float64 so display coordinates retain the sampled precision.
            points = normalized.numpy()[0].astype(np.float64) * SCALE + CENTER
            if not np.isfinite(points).all():
                return dict(base, status='unavailable', reason='The geographic model produced nonfinite location samples.',
                            seconds=time.monotonic() - started)
            accepted = shapely.intersects_xy(self.polygon, points[:, 0], points[:, 1])
            points = points[accepted]
            count = len(points)
            sampling = dict(draws=DRAWS, accepted=count, rejected=DRAWS - count,
                            conditional_denominator=count, seed=seed, min_accepted=MIN_ACCEPTED,
                            estimated_planar_mass_inside_switzerland=count / DRAWS,
                            method='Seeded independent mixture draws, then exact Swiss-polygon rejection.',
                            qualification='Inside fraction is a normalization diagnostic, not the probability that the photograph is Swiss. '
                                          'Monte Carlo errors describe numerical sampling only, not predictive accuracy.')
            if count < MIN_ACCEPTED:
                return dict(base, status='unavailable', sampling=sampling,
                            reason='Too few draws fell inside Switzerland for a reliable numerical map; no location was fabricated.',
                            seconds=time.monotonic() - started)
            cells, _, cell_counts = _bins(points, CELL_M)
            raster = dict(cell_m=CELL_M,
                          items=[dict(e=int(key[0] * CELL_M), n=int(key[1] * CELL_M),
                                      mass=int(n) / count, draws=int(n))
                                 for key, n in zip(cells, cell_counts)],
                          total_mass=float(cell_counts.sum() / count),
                          qualification='Every accepted draw contributes to this raster. Zero-draw cells are omitted, '
                                        'not proven impossible. Border cells contain only country-interior sample mass.')
            tiles, inverse, tile_counts = _bins(points, REGION_M)
            # Sorting by coordinates resolves tied masses without inspecting images.
            selected = np.lexsort((tiles[:, 1], tiles[:, 0], -tile_counts))[:REGION_LIMIT]
            regions = []
            for tile in selected:
                ix = np.flatnonzero(inverse == tile)
                density = self.log_prob(params, torch.from_numpy(
                    ((points[ix] - CENTER) / SCALE).astype(np.float32)), shared=True).numpy()[0]
                if not np.isfinite(density).all():
                    return dict(base, status='unavailable', sampling=sampling,
                                reason='The geographic model produced a nonfinite density while locating inquiry-area markers.',
                                seconds=time.monotonic() - started)
                peak = points[ix[int(np.argmax(density))]]
                e0, n0 = (tiles[tile] * REGION_M).tolist()
                mass = int(tile_counts[tile]) / count
                bbox = [e0, n0, e0 + REGION_M, n0 + REGION_M]
                orientation = _settlement_orientation(bbox, self.cities)
                regions.append(dict(id=f'LV95-{e0}-{n0}-{REGION_M}',
                                    bbox=bbox,
                                    e=float(peak[0]), n=float(peak[1]), mass=mass,
                                    mc_se=math.sqrt(mass * (1 - mass) / count),
                                    draws=int(tile_counts[tile]),
                                    label=orientation['label'], orientation=orientation,
                                    marker='Highest-density sampled location within this inquiry square.'))
        return dict(base, status='available', raster=raster, regions=regions, sampling=sampling,
                    region_cell_m=REGION_M, region_scope='The five largest nonoverlapping 25 km inquiry squares by conditional model mass.',
                    other_region_mass=max(0., 1. - sum(r['mass'] for r in regions)),
                    seconds=time.monotonic() - started)

"""Local, descriptive map of the completed national A context fields.

No retrieval index, recall qualification, photograph, or network routing is used.
Viewport aggregation is display-only; exact-ID and coordinate lookup use the full
eligible anchor roster. This module does not create another vector copy.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pyarrow.parquet as pq


RADII = (100, 250, 500, 1000)
WIDTH = 2112
SOURCE = ('Google', 'Mapillary panorama', 'Mapillary panorama CH', 'Apple')
ATTACHMENT = ('unprocessed', 'matched', 'ambiguous', 'unmatched', 'prohibited',
              'unknown', 'vertical_ambiguous')
HTML = Path(__file__).with_suffix('.html')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(path: Path) -> dict:
    stat = path.stat()
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size)


def as_json(value):
    if isinstance(value, np.generic):
        return as_json(value.item())
    if isinstance(value, np.ndarray):
        return [as_json(item) for item in value.tolist()]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Incomplete(Exception):
    """The descriptive field is not yet complete and bound."""


class DescriptiveViewer:
    def __init__(self, descriptive: Path, materialized: Path, *, network: Path | None = None,
                 point_cap: int = 5000):
        self.descriptive = Path(descriptive).resolve()
        self.materialized = Path(materialized).resolve()
        self.network = Path(network).resolve() if network else self.materialized.parent.parent.resolve()
        self.point_cap = int(point_cap)
        if self.point_cap < 1 or self.point_cap > 20000:
            raise ValueError('point_cap must be 1..20000')
        self.ready = False
        self._scalar_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

    def _load_json(self, path: Path) -> dict:
        if not path.exists():
            raise Incomplete(f'Missing {path.name}')
        return json.loads(path.read_text())

    def open(self):
        """Check completed receipts before exposing any map or score value."""
        if self.ready:
            return self
        bp = self.descriptive / 'binding.json'
        binding = self._load_json(bp)
        binding_sha = sha(bp)
        status = self._load_json(self.descriptive / 'status.json')
        parent_bp = self.materialized / 'binding.json'
        parent = self._load_json(parent_bp)
        parent_sha = sha(parent_bp)
        parent_status = self._load_json(self.materialized / 'status.json')
        if not parent_status.get('complete') or not status.get('complete'):
            raise Incomplete('Four-radius descriptive fields are not complete')
        if parent.get('schema') != 'national_a_materialize/1' or \
                binding.get('schema') != 'national_a_descriptive_binding/1':
            raise ValueError('Unexpected parent field schema')
        if binding.get('materialized_binding_sha256') != parent_sha:
            raise ValueError('Descriptive/parent binding mismatch')
        if binding.get('anchor_count') != parent.get('anchor_count') or \
                binding.get('anchor_ids_sha256') != parent.get('anchor_ids_sha256') or \
                binding.get('bank_ids_sha256') != parent.get('bank_ids_sha256') or \
                binding.get('bank_rows') != parent.get('bank_rows'):
            raise ValueError('Descriptive anchor roster mismatch')
        if status.get('binding_sha256') != binding_sha:
            raise ValueError('Descriptive status binding mismatch')
        if status.get('rows_completed') != parent['anchor_count'] or \
                status.get('target_rows') != parent['anchor_count']:
            raise ValueError('Incomplete descriptive row coverage')
        if binding.get('radii_m') != list(RADII) or binding.get('axes') != WIDTH:
            raise ValueError('Descriptive vector shape mismatch')
        if binding.get('descriptive_only') is not True or \
                binding.get('split_safe_for_validation') is not False or \
                binding.get('allowed_donor_tracks') != [0, 1, 2] or \
                binding.get('catalog_binding') != parent.get('catalog_binding') or \
                binding.get('weighting') != 'capture_equal' or \
                binding.get('include_same_group') is not True or \
                binding.get('minimum_donors') != 1:
            raise ValueError('Descriptive-use boundary is missing')
        anchors = np.load(self.materialized / 'anchors.npy', mmap_mode='r', allow_pickle=False)
        if anchors.dtype != np.int64 or anchors.ndim != 1 or len(anchors) != parent['anchor_count'] or \
                np.any(np.diff(anchors) <= 0) or \
                hashlib.sha256(np.asarray(anchors).tobytes()).hexdigest() != parent['anchor_ids_sha256']:
            raise ValueError('Parent anchor identity mismatch')
        bank_receipt = self._load_json(self.materialized / 'bank_receipt.json')
        bank_path = self.materialized / 'bank.npy'
        bank_ids_path = self.materialized / 'bank_ids.npy'
        if bank_receipt.get('binding_sha256') != parent_sha or \
                bank_receipt.get('bank_identity') != identity(bank_path):
            raise ValueError('Local-score bank identity changed')
        if binding.get('bank_receipt_sha256') != sha(self.materialized / 'bank_receipt.json') or \
                binding.get('bank_identity') != identity(bank_path):
            raise ValueError('Descriptive bank provenance mismatch')
        bank_ids = np.load(bank_ids_path, mmap_mode='r', allow_pickle=False)
        if bank_ids.dtype != np.int64 or bank_ids.ndim != 1 or len(bank_ids) != parent['bank_rows'] or \
                hashlib.sha256(np.asarray(bank_ids).tobytes()).hexdigest() != parent['bank_ids_sha256']:
            raise ValueError('Local-score bank IDs mismatch')
        bank_rows = np.searchsorted(bank_ids, anchors)
        if np.any(bank_rows >= len(bank_ids)) or not np.array_equal(bank_ids[bank_rows], anchors):
            raise ValueError('Anchor not present in local-score bank')
        bank = np.load(bank_path, mmap_mode='r', allow_pickle=False)
        if bank.shape != (len(bank_ids), WIDTH) or bank.dtype != np.float32:
            raise ValueError('Local-score bank shape changed')
        means = {}
        mean_identities = {}
        for radius in RADII:
            path = self.descriptive / f'means_{radius}.npy'
            arr = np.load(path, mmap_mode='r', allow_pickle=False)
            if arr.shape != (len(anchors), WIDTH) or arr.dtype != np.float64:
                raise ValueError(f'Descriptive mean shape changed for {radius}m')
            means[radius] = arr
            mean_identities[str(radius)] = identity(path)
        size = int(binding.get('chunk_size', 0))
        if size < 1:
            raise ValueError('Invalid descriptive chunk size')
        chunks = (len(anchors) + size - 1) // size
        if status.get('chunks_completed') != chunks or status.get('target_chunks') != chunks:
            raise ValueError('Incomplete descriptive chunk coverage')
        metadata = {}
        required = ('capture_id', 'capture_e', 'capture_n', 'group_id', 'source_code',
                    'capture_track', 'available', 'donor_count', 'group_count',
                    'singleton', 'trace_variance', 'nearest_distance_m', 'farthest_distance_m',
                    'source_counts', 'track_counts', 'own_group_count',
                    'own_group_fraction', 'own_group_only', 'zero_distance_count')
        for index in range(chunks):
            start, stop = index * size, min((index + 1) * size, len(anchors))
            path = self.descriptive / 'chunks' / f'chunk_{index:06d}.npz'
            receipt = self._load_json(path.with_suffix('.json'))
            if receipt.get('binding_sha256') != binding_sha or \
                    receipt.get('start') != start or receipt.get('stop') != stop or \
                    receipt.get('rows') != stop - start or \
                    receipt.get('metadata_identity') != identity(path) or \
                    receipt.get('metadata_sha256') != sha(path) or \
                    receipt.get('mean_file_identities') != mean_identities or \
                    set(receipt.get('mean_sha256', {})) != set(mean_identities) or \
                    receipt.get('anchor_ids_sha256') != hashlib.sha256(np.asarray(anchors[start:stop]).tobytes()).hexdigest():
                raise ValueError(f'Descriptive chunk receipt {index} mismatch')
            with np.load(path, allow_pickle=False) as z:
                if not set(required).issubset(z.files) or \
                        not np.array_equal(z['capture_id'], anchors[start:stop]):
                    raise ValueError(f'Descriptive metadata {index} mismatch')
                for field in required:
                    metadata.setdefault(field, []).append(np.asarray(z[field]))
        metadata = {field: np.concatenate(parts) for field, parts in metadata.items()}
        if np.any(metadata['capture_track'] == 3) or \
                np.any((metadata['source_code'] < 0) | (metadata['source_code'] > 3)) or \
                not np.isfinite(metadata['capture_e']).all() or not np.isfinite(metadata['capture_n']).all():
            raise ValueError('Protected/invalid observation in descriptive roster')
        if metadata['donor_count'].shape != (len(anchors), 4) or \
                metadata['source_counts'].shape != (len(anchors), 4, 4) or \
                metadata['track_counts'].shape != (len(anchors), 4, 4):
            raise ValueError('Descriptive metadata shapes differ')
        if not np.array_equal(metadata['available'], metadata['donor_count'] > 0) or \
                np.any(metadata['own_group_count'] > metadata['donor_count']) or \
                np.any(metadata['donor_count'] < 0):
            raise ValueError('Descriptive availability/counts differ')
        strict_size = int(parent.get('chunk_size', 0))
        strict_chunks = (len(anchors) + strict_size - 1) // strict_size if strict_size else 0
        if strict_size < 1 or parent_status.get('binding_sha256') != parent_sha or \
                parent_status.get('chunks_completed') != strict_chunks:
            raise ValueError('Original strict field metadata is incomplete')
        strict_parts = []
        for index in range(strict_chunks):
            start, stop = index * strict_size, min((index + 1) * strict_size, len(anchors))
            path = self.materialized / 'chunks' / f'chunk_{index:06d}.npz'
            receipt = self._load_json(path.with_suffix('.json'))
            if receipt.get('binding_sha256') != parent_sha or \
                    receipt.get('start') != start or receipt.get('stop') != stop or \
                    receipt.get('rows') != stop - start or \
                    receipt.get('anchor_ids_sha256') != hashlib.sha256(np.asarray(anchors[start:stop]).tobytes()).hexdigest() or \
                    receipt.get('metadata_identity') != identity(path) or \
                    receipt.get('metadata_sha256') != sha(path):
                raise ValueError(f'Original strict metadata receipt {index} mismatch')
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(z['capture_id'], anchors[start:stop]) or \
                        z['supported'].shape != (stop - start, 4):
                    raise ValueError(f'Original strict metadata {index} differs')
                strict_parts.append(np.asarray(z['supported']))
        strict_support = np.concatenate(strict_parts)
        catalog_manifest = self._load_json(self.network / 'catalog/manifest.json')
        public_manifest = self._load_json(self.network / 'attachments/public.json')
        identity_receipt = self._load_json(self.network / 'identity/receipt.json')
        expected_catalog_manifest = parent['catalog_binding']['catalog_manifest_sha256']
        if sha(self.network / 'catalog/manifest.json') != expected_catalog_manifest or \
                public_manifest.get('status') != 'complete' or public_manifest.get('mode') != 'public' or \
                public_manifest.get('binding', {}).get('catalog_manifest_sha256') != expected_catalog_manifest:
            raise ValueError('Catalog/public attachment binding differs')
        catalog_path = self.network / 'catalog/catalog.parquet'
        if catalog_manifest.get('output', {}).get('bytes') != catalog_path.stat().st_size or \
                sha(catalog_path) != identity_receipt.get('catalog_sha256'):
            raise ValueError('Catalog payload differs from identity receipt')
        table = pq.read_table(catalog_path, columns=['capture_id', 'capture_e', 'capture_n',
                              'group_id', 'source_code', 'capture_track', 'score_access',
                              'complete_four_supported'])
        catalog = {name: table[name].to_numpy() for name in table.column_names}
        catalog_ids = catalog['capture_id']
        if catalog_ids.dtype != np.int64 or np.any(np.diff(catalog_ids) <= 0):
            raise ValueError('Catalog IDs are not sorted unique int64')
        catalog_rows = np.searchsorted(catalog_ids, bank_ids)
        if np.any(catalog_rows >= len(catalog_ids)) or \
                not np.array_equal(catalog_ids[catalog_rows], bank_ids):
            raise ValueError('Local-score ID is absent from catalog')
        if not np.all(catalog['score_access'][catalog_rows] & catalog['complete_four_supported'][catalog_rows]) or \
                np.any(catalog['capture_track'][catalog_rows] == 3):
            raise ValueError('Protected or incomplete local score in bank')
        public = np.load(self.network / 'attachments/public.npy', mmap_mode='r', allow_pickle=False)
        if public.shape != (len(catalog_ids),) or not public.dtype.fields or \
                'status' not in public.dtype.fields or np.any(public['status'][catalog_rows] > 6):
            raise ValueError('Public attachment status schema differs')
        full_status_count = np.bincount(public['status'], minlength=len(ATTACHMENT))
        if any(int(full_status_count[i]) != public_manifest.get('counts', {}).get(name)
               for i, name in enumerate(ATTACHMENT)):
            raise ValueError('Public attachment status counts differ from completed manifest')
        anchor_catalog_rows = np.searchsorted(catalog_ids, anchors)
        if not np.array_equal(catalog_ids[anchor_catalog_rows], anchors) or \
                not np.all(public['status'][anchor_catalog_rows] == 1):
            raise ValueError('Context anchor attachment differs')
        for name in ('capture_e', 'capture_n', 'group_id', 'source_code', 'capture_track'):
            if not np.array_equal(metadata[name], catalog[name][anchor_catalog_rows]):
                raise ValueError(f'Context/catalog {name} differs')
        roster = {name: catalog[name][catalog_rows] for name in
                  ('capture_e', 'capture_n', 'group_id', 'source_code', 'capture_track')}
        roster['attachment_status'] = np.asarray(public['status'][catalog_rows])
        attached_row = np.full(len(bank_ids), -1, np.int32)
        attached_row[bank_rows] = np.arange(len(anchors), dtype=np.int32)
        if not np.isfinite(roster['capture_e']).all() or \
                not np.isfinite(roster['capture_n']).all() or \
                np.any((roster['source_code'] < 0) | (roster['source_code'] > 3)):
            raise ValueError('Invalid local-score observer metadata')
        self.binding, self.binding_sha = binding, binding_sha
        self.anchors, self.bank_ids, self.bank, self.bank_rows, self.means = anchors, bank_ids, bank, bank_rows, means
        self.meta = metadata
        self.strict_support = strict_support
        self.roster = roster
        self.attached_row = attached_row
        self.ready = True
        return self

    @staticmethod
    def selection(radius: int, coordinate: int) -> tuple[int, int]:
        radius, coordinate = int(radius), int(coordinate)
        if radius not in RADII or coordinate < 0 or coordinate >= WIDTH:
            raise ValueError('Select radius 100/250/500/1000 and coordinate 0..2111')
        return radius, coordinate

    def observation(self, row: int, radius: int, coordinate: int) -> dict:
        self.open()
        radius, coordinate = self.selection(radius, coordinate)
        if row < 0 or row >= len(self.bank_ids):
            raise KeyError('Capture is outside the permitted local-score roster')
        k = RADII.index(radius)
        anchor_row = int(self.attached_row[row])
        attached = anchor_row >= 0
        donor_count = int(self.meta['donor_count'][anchor_row, k]) if attached else 0
        local = float(self.bank[row, coordinate])
        context = float(self.means[radius][anchor_row, coordinate]) if donor_count else None
        if not math.isfinite(local) or (context is not None and not math.isfinite(context)):
            raise ValueError('Nonfinite bound score value')
        own = int(self.meta['own_group_count'][anchor_row, k]) if attached else 0
        status = int(self.roster['attachment_status'][row])
        context_status = ('available' if donor_count else 'unknown_no_donors' if attached else
                          'unavailable_public_attachment_' + ATTACHMENT[status] if status != 1 else
                          'unavailable_outside_descriptive_anchor_roster')
        return dict(capture_id=int(self.bank_ids[row]), e=float(self.roster['capture_e'][row]),
                    n=float(self.roster['capture_n'][row]), group_id=int(self.roster['group_id'][row]),
                    source_code=int(self.roster['source_code'][row]),
                    source=SOURCE[int(self.roster['source_code'][row])],
                    capture_track=int(self.roster['capture_track'][row]),
                    public_attachment_status=ATTACHMENT[status], descriptive_anchor=bool(attached),
                    radius_m=radius,
                    model_coordinate=coordinate, local_value=as_json(local),
                    context_value=as_json(context),
                    context_status=context_status,
                    donor_count=donor_count if attached else None,
                    group_count=int(self.meta['group_count'][anchor_row, k]) if attached else None,
                    source_counts=as_json(self.meta['source_counts'][anchor_row, k]) if attached else None,
                    track_counts=as_json(self.meta['track_counts'][anchor_row, k]) if attached else None,
                    own_group_donor_count=own if attached else None,
                    own_group_fraction=as_json(float(self.meta['own_group_fraction'][anchor_row, k])) if donor_count else None,
                    own_group_only=bool(self.meta['own_group_only'][anchor_row, k]) if attached else None,
                    zero_distance_donor_count=int(self.meta['zero_distance_count'][anchor_row, k]) if attached else None,
                    singleton=bool(self.meta['singleton'][anchor_row, k]) if attached else None,
                    trace_variance=as_json(float(self.meta['trace_variance'][anchor_row, k])) if attached else None,
                    nearest_donor_distance_m=as_json(float(self.meta['nearest_distance_m'][anchor_row, k])) if donor_count else None,
                    farthest_donor_distance_m=as_json(float(self.meta['farthest_distance_m'][anchor_row, k])) if donor_count else None,
                    strict_support_sensitivity=bool(self.strict_support[anchor_row, k]) if attached else None)

    def _scalar(self, radius: int, coordinate: int, channel: str) -> np.ndarray:
        """Bounded per-coordinate RAM cache; no persisted duplicate field."""
        key = (radius, coordinate, channel)
        if key in self._scalar_cache:
            self._scalar_cache.move_to_end(key)
            return self._scalar_cache[key]
        if channel == 'local':
            arr = np.asarray(self.bank[:, coordinate], dtype=np.float32).copy()
        else:
            values = np.asarray(self.means[radius][:, coordinate], dtype=np.float64).copy()
            arr = np.full(len(self.bank_ids), np.nan, np.float64)
            arr[self.bank_rows] = values
            available = self.meta['available'][:, RADII.index(radius)]
            arr[self.bank_rows[~available]] = np.nan
        self._scalar_cache[key] = arr
        while len(self._scalar_cache) > 4:
            self._scalar_cache.popitem(last=False)
        return arr

    def capture(self, capture_id: int, radius: int, coordinate: int) -> dict:
        self.open()
        row = int(np.searchsorted(self.bank_ids, int(capture_id)))
        if row == len(self.bank_ids) or int(self.bank_ids[row]) != int(capture_id):
            raise KeyError('Capture is not in the permitted local-score roster')
        return self.observation(row, radius, coordinate)

    def nearby(self, e: float, n: float, radius: int, coordinate: int) -> dict:
        self.open()
        e, n = float(e), float(n)
        if not (math.isfinite(e) and math.isfinite(n) and 2_000_000 <= e <= 3_000_000 and
                800_000 <= n <= 1_500_000):
            raise ValueError('Expected finite LV95 easting/northing')
        distances = (self.roster['capture_e'] - e)**2 + (self.roster['capture_n'] - n)**2
        row = int(np.argmin(distances))
        result = self.observation(row, radius, coordinate)
        result['lookup_distance_m'] = math.sqrt(float(distances[row]))
        return result

    def viewport(self, emin: float, nmin: float, emax: float, nmax: float,
                 radius: int, coordinate: int, *, channel: str = 'availability', bins: int = 48) -> dict:
        self.open()
        radius, coordinate = self.selection(radius, coordinate)
        if channel not in ('availability', 'local', 'context'):
            raise ValueError('channel must be availability/local/context')
        box = [float(v) for v in (emin, nmin, emax, nmax)]
        if not all(math.isfinite(v) for v in box) or not (2_000_000 <= emin < emax <= 3_000_000 and
                800_000 <= nmin < nmax <= 1_500_000):
            raise ValueError('Expected valid LV95 viewport')
        if bins < 8 or bins > 128:
            raise ValueError('bins must be 8..128')
        e, n = self.roster['capture_e'], self.roster['capture_n']
        rows = np.flatnonzero((e >= emin) & (e <= emax) & (n >= nmin) & (n <= nmax))
        if len(rows) <= self.point_cap:
            points = [self.observation(int(row), radius, coordinate) for row in rows]
            return dict(mode='observations', display_only=False, total_visible=len(rows),
                        returned=len(points), point_cap=self.point_cap, observations=points)
        # Display aggregation includes every visible observation; it is never a
        # sampling rule for scientific analysis or exact lookup.
        ix = np.minimum(bins - 1, ((e[rows] - emin) / (emax - emin) * bins).astype(np.int32))
        iy = np.minimum(bins - 1, ((n[rows] - nmin) / (nmax - nmin) * bins).astype(np.int32))
        key = ix + bins * iy
        count = np.bincount(key, minlength=bins * bins)
        anchor_pos_all = self.attached_row[rows]
        attached = anchor_pos_all >= 0
        if channel == 'availability':
            # No mean or local-score payload read for the default overview.
            available = attached.copy()
            available_rows = np.flatnonzero(available)
            available[available_rows] = self.meta['available'][anchor_pos_all[available_rows], RADII.index(radius)]
        else:
            available = np.zeros(len(rows), bool)
            available[attached] = self.meta['available'][anchor_pos_all[attached], RADII.index(radius)]
        local_sum = context_sum = None
        if channel == 'local':
            local = np.asarray(self._scalar(radius, coordinate, 'local')[rows], dtype=np.float64)
            local_sum = np.bincount(key, weights=local, minlength=len(count))
        elif channel == 'context':
            context = np.asarray(self._scalar(radius, coordinate, 'context')[rows], dtype=np.float64)
            if np.any(available & ~np.isfinite(context)):
                raise ValueError('Nonfinite available context value')
            context_sum = np.bincount(key[available], weights=context[available], minlength=len(count))
        available_count = np.bincount(key[available], minlength=len(count))
        zero_donor_count = np.bincount(key[attached & ~available], minlength=len(count))
        unattached_count = np.bincount(key[~attached], minlength=len(count))
        cells = []
        for cell in np.flatnonzero(count):
            x, y = int(cell % bins), int(cell // bins)
            cells.append(dict(e=emin + (x + .5) * (emax - emin) / bins,
                              n=nmin + (y + .5) * (nmax - nmin) / bins,
                              observations=int(count[cell]), available_context=int(available_count[cell]),
                              unknown_zero_donor_context=int(zero_donor_count[cell]),
                              unattached_context=int(unattached_count[cell]),
                              context_availability_fraction=float(available_count[cell] / count[cell]),
                              local_mean=as_json(float(local_sum[cell] / count[cell]))
                              if local_sum is not None else None,
                              context_mean=as_json(float(context_sum[cell] / available_count[cell]))
                              if context_sum is not None and available_count[cell] else None))
        return dict(mode='display_aggregation', display_only=True, total_visible=len(rows),
                    returned=len(cells), point_cap=self.point_cap, bins_per_axis=bins, cells=cells,
                    channel=channel, note='All visible observations contribute; bins are for display only.')

    def status(self) -> dict:
        self.open()
        return dict(status='ready', eligible_local_observations=len(self.bank_ids),
                    descriptive_anchors=len(self.anchors), radii_m=RADII,
                    model_coordinates=WIDTH, point_cap=self.point_cap,
                    descriptive_only=True, split_safe_for_validation=False,
                    map_geometry='original_observer_positions_LV95',
                    context_weights='equal_capture', network_image_coverage='not_established')


def serve(viewer: DescriptiveViewer, port: int):
    viewer.open()  # Never publish a half-complete or unbound field.

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/':
                body, mime, code = HTML.read_bytes(), 'text/html; charset=utf-8', 200
            else:
                try:
                    q = parse_qs(url.query, strict_parsing=True)
                    one = lambda key: q[key][0] if len(q[key]) == 1 else (_ for _ in ()).throw(ValueError(key))
                    if url.path == '/api/status':
                        data = viewer.status()
                    elif url.path == '/api/capture':
                        data = viewer.capture(int(one('id')), int(one('radius')), int(one('coordinate')))
                    elif url.path == '/api/nearby':
                        data = viewer.nearby(float(one('e')), float(one('n')),
                                             int(one('radius')), int(one('coordinate')))
                    elif url.path == '/api/viewport':
                        data = viewer.viewport(float(one('emin')), float(one('nmin')),
                                               float(one('emax')), float(one('nmax')),
                                               int(one('radius')), int(one('coordinate')),
                                               channel=one('channel'))
                    else:
                        raise KeyError('Unknown endpoint')
                    body, mime, code = json.dumps(data, allow_nan=False).encode(), 'application/json', 200
                except (ValueError, KeyError, Incomplete) as exc:
                    code = 404 if isinstance(exc, KeyError) else 400
                    body, mime = json.dumps({'error': str(exc)}).encode(), 'application/json'
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--descriptive', type=Path, required=True)
    parser.add_argument('--materialized', type=Path, required=True)
    parser.add_argument('--network', type=Path, help='Bound conditioner root; inferred from materialized parent')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--point-cap', type=int, default=5000)
    args = parser.parse_args(argv)
    serve(DescriptiveViewer(args.descriptive, args.materialized, network=args.network,
                            point_cap=args.point_cap), args.port)


if __name__ == '__main__':
    main()

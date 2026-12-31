"""Local-only inspection of retained national Package A fields and search lists.

This server never computes new scores or searches. It reads one received field
chunk and one received search chunk for an exact ID; a nearby LV95 lookup builds
a small metadata-only coordinate array lazily. Photographs are requested only
for an observed anchor and at most eight of its selected distant partners.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
HTML = HERE / 'national_a_viewer.html'
RADII = (100, 250, 500, 1000)
SOURCE = ('Google', 'Mapillary panorama', 'Mapillary panorama CH', 'Apple')
FAMILY = ('Google', 'Mapillary', 'Apple')
IMAGE_NAME = re.compile(r'^[A-Za-z0-9_-]+\.jpg$')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def identity(path: Path) -> dict:
    s = path.stat()
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size)


def value(x):
    if isinstance(x, np.ndarray):
        return [value(y) for y in x.tolist()]
    if isinstance(x, np.generic):
        return value(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class Pending(Exception):
    """An expected stage has not yet produced a complete received artifact."""


class NationalAViewer:
    def __init__(self, materialized: Path, retrieval: Path, cache: Path, *, photo_loader=None):
        self.materialized = Path(materialized).resolve()
        self.retrieval = Path(retrieval).resolve()
        self.cache = Path(cache).resolve()
        self._binding = None
        self._binding_sha = None
        self._anchors = None
        self._meta_cache: OrderedDict[int, dict] = OrderedDict()
        self._coords = None
        self._photo_loader = photo_loader

    def _base(self):
        if self._binding is not None:
            return
        bp = self.materialized / 'binding.json'
        ap = self.materialized / 'anchors.npy'
        if not bp.exists() or not ap.exists():
            raise Pending('National field roster is pending.')
        binding = json.loads(bp.read_text())
        ids = np.load(ap, mmap_mode='r', allow_pickle=False)
        if binding.get('schema') != 'national_a_materialize/1' or \
                ids.dtype != np.int64 or ids.ndim != 1 or \
                len(ids) != binding.get('anchor_count') or \
                np.any(np.diff(ids) <= 0) or \
                hashlib.sha256(np.asarray(ids).tobytes()).hexdigest() != binding.get('anchor_ids_sha256'):
            raise ValueError('National anchor roster/binding mismatch')
        self._binding, self._binding_sha, self._anchors = binding, sha(bp), ids

    def _chunk(self, index: int) -> dict:
        self._base()
        if index in self._meta_cache:
            self._meta_cache.move_to_end(index)
            return self._meta_cache[index]
        size = int(self._binding['chunk_size'])
        start = index * size
        stop = min(start + size, len(self._anchors))
        if start >= stop:
            raise KeyError('Anchor row outside national roster')
        path = self.materialized / 'chunks' / f'chunk_{index:06d}.npz'
        marker_path = path.with_suffix('.json')
        if not path.exists() or not marker_path.exists():
            raise Pending(f'Field chunk {index} is pending.')
        marker = json.loads(marker_path.read_text())
        expected_ids = np.asarray(self._anchors[start:stop], np.int64)
        if marker.get('binding_sha256') != self._binding_sha or \
                marker.get('index') != index or marker.get('start') != start or \
                marker.get('stop') != stop or marker.get('rows') != len(expected_ids) or \
                marker.get('anchor_ids_sha256') != hashlib.sha256(expected_ids.tobytes()).hexdigest() or \
                marker.get('metadata_identity') != identity(path) or \
                marker.get('metadata_sha256') != sha(path):
            raise ValueError(f'Field chunk {index} receipt changed')
        with np.load(path, allow_pickle=False) as z:
            fields = {name: np.asarray(z[name]) for name in z.files}
        if not np.array_equal(fields.get('capture_id'), expected_ids):
            raise ValueError(f'Field chunk {index} IDs differ')
        self._meta_cache[index] = fields
        if len(self._meta_cache) > 8:
            self._meta_cache.popitem(last=False)
        return fields

    def row(self, capture_id: int) -> int:
        self._base()
        row = int(np.searchsorted(self._anchors, capture_id))
        if row >= len(self._anchors) or int(self._anchors[row]) != capture_id:
            raise KeyError('Capture is not an eligible matched national A anchor')
        return row

    def nearby(self, e: float, n: float) -> int:
        self._base()
        if not (math.isfinite(e) and math.isfinite(n) and 2_000_000 <= e <= 3_000_000 and
                900_000 <= n <= 1_500_000):
            raise ValueError('Expected finite Swiss LV95 easting/northing')
        if self._coords is None:
            # Metadata only; no vector, image or source-score file is opened.
            count = len(self._anchors)
            coords = np.empty((count, 2), np.float64)
            size = int(self._binding['chunk_size'])
            for i in range((count + size - 1) // size):
                z = self._chunk(i)
                start = i * size
                stop = start + len(z['capture_id'])
                coords[start:stop, 0] = z['capture_e']
                coords[start:stop, 1] = z['capture_n']
            if not np.isfinite(coords).all():
                raise ValueError('National LV95 coordinates are incomplete')
            self._coords = coords
        squared = (self._coords[:, 0] - e)**2 + (self._coords[:, 1] - n)**2
        return int(np.argmin(squared))

    def metadata(self, row: int) -> dict:
        self._base()
        z = self._chunk(row // int(self._binding['chunk_size']))
        j = row % int(self._binding['chunk_size'])
        fields = ('capture_id', 'capture_e', 'capture_n', 'group_id', 'source_code',
                  'capture_track', 'year', 'season', 'source_offset_m')
        item = {name: value(z[name][j]) for name in fields}
        item['source'] = SOURCE[int(item['source_code'])]
        item['provider_family'] = FAMILY[(0, 1, 1, 2)[int(item['source_code'])]]
        item['contexts'] = []
        for k, radius in enumerate(RADII):
            context = dict(radius_m=radius)
            for name in ('supported', 'donor_count', 'group_count', 'ess', 'trace_variance',
                         'source_counts', 'source_weight_mass', 'season_counts',
                         'season_weight_mass', 'year_min', 'year_max',
                         'year_distinct', 'year_unknown_count', 'same_group_removed'):
                context[name] = value(z[name][j, k])
            context['missing_reason'] = None if context['supported'] else \
                ('fewer_than_8_donors' if context['donor_count'] < 8 else 'fewer_than_2_groups')
            item['contexts'].append(context)
        return item

    def _search_receipts(self):
        run_path = self.retrieval / 'search_run.json'
        qual_path = self.retrieval / 'qualification.json'
        if not run_path.exists() or not qual_path.exists():
            raise Pending('Distant comparison catalogue or recall qualification is pending.')
        run = json.loads(run_path.read_text())
        qual = json.loads(qual_path.read_text())
        if not qual.get('admitted'):
            raise Pending('Distant search has not passed the registered recall gate.')
        if run.get('binding_sha256') != self._binding_sha or \
                run.get('anchor_ids_sha256') != self._binding['anchor_ids_sha256'] or \
                run.get('qualification_sha256') != sha(qual_path) or \
                qual.get('binding_sha256') != self._binding_sha:
            raise ValueError('Distant search/field binding mismatch')
        return run, qual

    def matches(self, row: int) -> dict:
        self._base()
        try:
            run, qual = self._search_receipts()
        except Pending as exc:
            return dict(status='pending', message=str(exc), lists=[])
        qsize = int(run['query_chunk_size'])
        index = row // qsize
        path = self.retrieval / 'search_chunks' / f'chunk_{index:06d}.json'
        if not path.exists():
            return dict(status='pending', message=f'Search chunk {index} is pending.', lists=[])
        data = json.loads(path.read_text())
        start, stop = index * qsize, min((index + 1) * qsize, len(self._anchors))
        expected_ids = np.asarray(self._anchors[start:stop], np.int64)
        if data.get('binding_sha256') != self._binding_sha or \
                data.get('panel_ids_sha256') != qual.get('panel_ids_sha256') or \
                data.get('qualification_sha256') != run['qualification_sha256'] or \
                data.get('chunk_index') != index or data.get('query_chunk_size') != qsize or \
                data.get('start') != start or data.get('stop') != stop or \
                data.get('query_ids_sha256') != hashlib.sha256(expected_ids.tobytes()).hexdigest():
            raise ValueError('Search chunk binding differs')
        query_id = int(self._anchors[row])
        anchor = self.metadata(row)
        lists = []
        expected = {(channel, family, list_type)
                    for channel in (('local', 'context500') if anchor['contexts'][2]['supported'] else ('local',))
                    for family in FAMILY for list_type in ('raw', 'diverse')}
        seen = set()
        for record in data['records']:
            if record['query_id'] != query_id:
                continue
            key = (record['channel'], record['target_family'], record['list'])
            if key not in expected or key in seen:
                raise ValueError('Search query has an unexpected or duplicate list')
            seen.add(key)
            if record['channel'] not in ('local', 'context500') or \
                    record['target_family'] not in FAMILY or record['list'] not in ('raw', 'diverse') or \
                    len(record['partner_ids']) != len(record['exact_l2']) or \
                    len(record['partner_ids']) > 8 or len(set(record['partner_ids'])) != len(record['partner_ids']):
                raise ValueError('Search list schema or partner count differs')
            items = []
            for capture_id, l2 in zip(record['partner_ids'], record['exact_l2']):
                partner_row = self.row(int(capture_id))
                partner = self.metadata(partner_row)
                straight = math.hypot(partner['capture_e'] - anchor['capture_e'],
                                      partner['capture_n'] - anchor['capture_n']) / 1000
                if partner['provider_family'] != record['target_family'] or \
                        partner['group_id'] == anchor['group_id'] or straight < 100 or \
                        not math.isfinite(float(l2)) or float(l2) < 0:
                    raise ValueError('Search partner fails bound provider/group/distance gate')
                items.append(dict(capture_id=int(capture_id), exact_l2=float(l2),
                                  straight_line_km=straight, metadata=partner))
            lists.append(dict(channel=record['channel'], target_family=record['target_family'],
                              list_type=record['list'], items=items,
                              eligible_candidate_count=record['eligible_candidate_count'],
                              candidate_count=record['candidate_count'],
                              search_depth=record['search_depth'],
                              shortfall=record['list_shortfall'],
                              support_label=record['support_label']))
        if seen != expected:
            raise ValueError('Search query lacks required channel/provider/list coverage')
        return dict(status='ready', lists=lists,
                    limitation='HNSW candidate retrieval passed a fixed recall panel; these are exact L2 reranks of approximate candidates, not certified exhaustive national neighbours or empirical energy distances.')

    def query(self, *, capture_id: int | None = None, e: float | None = None,
              n: float | None = None) -> dict:
        try:
            row = self.row(capture_id) if capture_id is not None else self.nearby(float(e), float(n))
            anchor = self.metadata(row)
            matches = self.matches(row)
            if e is not None and n is not None:
                anchor['requested_position_distance_m'] = math.hypot(anchor['capture_e'] - e, anchor['capture_n'] - n)
            return dict(status='ready', anchor=anchor, matches=matches,
                        coordinate_reference='EPSG:2056',
                        note='Positions and straight lines are observed LV95 locations, not walking routes or regional boundaries.')
        except Pending as exc:
            return dict(status='pending', message=str(exc))

    def photos(self, anchor_id: int, partner_ids: list[int]) -> dict:
        if len(partner_ids) > 8 or len(set(partner_ids)) != len(partner_ids):
            raise ValueError('At most eight distinct selected partners may be requested')
        row = self.row(anchor_id)
        matches = self.matches(row)
        if matches['status'] != 'ready':
            raise Pending(matches['message'])
        allowed = {item['capture_id'] for listing in matches['lists'] for item in listing['items']}
        if not set(partner_ids).issubset(allowed):
            raise PermissionError('Requested partner is outside retained comparison lists')
        # The original adapter retrieves exact canonical captures. It records missing
        # views and never substitutes a nearby photograph.
        retrieve_photos = self._photo_loader
        if retrieve_photos is None:
            try:
                from .package_a_atlas import retrieve_photos
            except ImportError:
                from package_a_atlas import retrieve_photos
        requested = [anchor_id, *partner_ids]
        self.cache.mkdir(parents=True, exist_ok=True)
        photos = retrieve_photos(requested, self.cache, cached_only=False)
        if set(photos) != set(requested):
            raise ValueError('Exact photo adapter omitted requested capture identity')
        return dict(status='ready', photographs={str(k): v for k, v in photos.items()},
                    note='Exact canonical captures only. Missing views remain missing.')

    def status(self) -> dict:
        try:
            self._base()
        except Pending as exc:
            return dict(status='pending', message=str(exc))
        fields = self.materialized / 'status.json'
        field_status = json.loads(fields.read_text()) if fields.exists() else {'complete': False}
        try:
            run, qual = self._search_receipts()
            search = dict(status='qualified', query_count=run.get('query_count'),
                          chunk_count=run.get('chunk_count'), recall_admitted=qual.get('admitted'))
        except Pending as exc:
            search = dict(status='pending', message=str(exc))
        return dict(status='ready', anchor_count=len(self._anchors), fields=field_status,
                    search=search, coordinate_reference='EPSG:2056')


def handler(viewer: NationalAViewer):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(value(obj), allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    body = HTML.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:")
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers(); self.wfile.write(body); return
                if url.path == '/api/status':
                    self._json(200, viewer.status()); return
                if url.path == '/api/query':
                    q = parse_qs(url.query)
                    if 'capture_id' in q:
                        result = viewer.query(capture_id=int(q['capture_id'][0]))
                    else:
                        result = viewer.query(e=float(q['e'][0]), n=float(q['n'][0]))
                    self._json(200, result); return
                if url.path.startswith('/photos/images/'):
                    name = url.path.removeprefix('/photos/images/')
                    if not IMAGE_NAME.fullmatch(name):
                        raise ValueError('Invalid image name')
                    path = viewer.cache / 'images' / name
                    if not path.is_file():
                        self._json(404, {'error': 'Exact cached photograph unavailable'}); return
                    body = path.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers(); self.wfile.write(body); return
                self._json(404, {'error': 'Unknown route'})
            except (KeyError, ValueError, PermissionError) as exc:
                self._json(400, {'error': str(exc)})
            except Pending as exc:
                self._json(200, {'status': 'pending', 'message': str(exc)})

        def do_POST(self):
            if urlsplit(self.path).path != '/api/photos':
                self._json(404, {'error': 'Unknown route'}); return
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self._json(415, {'error': 'JSON request required'}); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Photo request exceeds 4 KB')
                data = json.loads(self.rfile.read(length))
                anchor_id = int(data['anchor_id'])
                partner_ids = [int(x) for x in data.get('partner_ids', [])]
                self._json(200, viewer.photos(anchor_id, partner_ids))
            except (KeyError, ValueError, PermissionError) as exc:
                self._json(400, {'error': str(exc)})
            except Pending as exc:
                self._json(200, {'status': 'pending', 'message': str(exc)})

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--materialized', type=Path, required=True)
    p.add_argument('--retrieval', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error('Port must be 1024..65535')
    viewer = NationalAViewer(a.materialized, a.retrieval, a.cache)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), handler(viewer))
    print(f'National A local viewer: http://127.0.0.1:{a.port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()

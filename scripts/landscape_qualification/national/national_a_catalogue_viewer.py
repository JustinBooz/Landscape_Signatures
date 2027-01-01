"""Read-only, partial national Package A catalogue inspection by exact capture ID."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
HTML = HERE / 'national_a_catalogue_viewer.html'
DEFAULT_ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
IMAGE_NAME = re.compile(r'^[A-Za-z0-9_-]+\.jpg$')


class PhotoBusy(Exception):
    """One exact-photo request is already being served."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(path: Path) -> dict:
    st = path.stat()
    return {'device': st.st_dev, 'inode': st.st_ino, 'bytes': st.st_size}


class CatalogueViewer:
    def __init__(self, root: Path, *, photo_loader=None):
        self.root = Path(root)
        self.catalogue = self.root / 'catalogue_20270101'
        self.scope = self.catalogue / 'full'
        self.binding_path = self.catalogue / 'binding.json'
        self.scope_path = self.scope / 'scope.json'
        self.anchor_path = self.root / 'materialized' / 'anchors.npy'
        self.photo_cache = self.catalogue / 'inspection_photos'
        self.photo_loader = photo_loader
        self.photo_slot = BoundedSemaphore(1)
        self.binding = json.loads(self.binding_path.read_text())
        self.scope_binding = json.loads(self.scope_path.read_text())
        if self.binding.get('schema') != 'national_a_catalogue_binding/1' or self.scope_binding.get('schema') != 'national_a_catalogue_scope/1' or self.scope_binding.get('mode') != 'full':
            raise ValueError('Expected full national catalogue bindings')
        if self.scope_binding.get('binding_sha256') != digest(self.binding_path) or self.scope_binding.get('query_ids_sha256') != self.binding.get('anchor_ids_sha256') or self.scope_binding.get('query_count') != self.binding.get('anchor_count') or self.scope_binding.get('query_chunk_size') != self.binding.get('query_chunk_size'):
            raise ValueError('Catalogue scope and binding differ')
        self.scope_sha = digest(self.scope_path)
        self.ids = np.load(self.anchor_path, mmap_mode='r', allow_pickle=False)
        if self.ids.dtype != np.int64 or self.ids.ndim != 1 or len(self.ids) != self.binding['anchor_count'] or np.any(np.diff(self.ids) <= 0) or hashlib.sha256(np.asarray(self.ids).tobytes()).hexdigest() != self.binding['anchor_ids_sha256']:
            raise ValueError('Anchor roster and catalogue binding differ')
        self.size = int(self.binding['query_chunk_size'])
        self.k = int(self.binding['top_k'])
        if self.size < 1 or self.k < 1 or self.binding['channel_names'] != ['local', 'context500'] or self.binding['provider_names'] != ['Google', 'Mapillary', 'Apple']:
            raise ValueError('Unsupported catalogue shape')

    def status(self) -> dict:
        path = self.scope / 'progress.json'
        if not path.exists():
            return {'status': 'pending', 'message': 'Progress receipt pending', 'target_rows': len(self.ids)}
        progress = json.loads(path.read_text())
        if progress.get('schema') != 'national_a_catalogue_progress/1' or progress.get('binding_sha256') != self.scope_binding['binding_sha256']:
            raise ValueError('Progress receipt differs from catalogue binding')
        return {key: progress.get(key) for key in ('rows_completed', 'target_rows', 'chunks_completed', 'target_chunks', 'complete', 'updated_unix', 'eta_seconds', 'paused_reason')} | {'status': 'ready', 'capture_order_bias': 'Completed chunks are in capture-ID order and are not a representative national sample.'}

    def query(self, capture_id: int) -> dict:
        row = int(np.searchsorted(self.ids, capture_id))
        if row >= len(self.ids) or int(self.ids[row]) != capture_id:
            return {'status': 'missing', 'capture_id': capture_id, 'reason': 'Capture ID is outside the eligible national anchor roster.'}
        chunk = row // self.size
        start, stop = chunk * self.size, min((chunk + 1) * self.size, len(self.ids))
        base = self.scope / 'shards' / f'chunk_{chunk:06d}'
        marker_path, payload = base.with_suffix('.json'), base.with_suffix('.npz')
        if not marker_path.exists():
            return {'status': 'pending', 'capture_id': capture_id, 'chunk': chunk, 'message': 'This capture is eligible, but its completed shard receipt is not present yet.'}
        if not payload.exists():
            raise ValueError(f'Receipted shard {chunk} has no payload')
        marker = json.loads(marker_path.read_text())
        expected = {'schema': 'national_a_catalogue_shard/1', 'index': chunk, 'start': start, 'stop': stop, 'rows': stop-start,
                    'scope_sha256': self.scope_sha, 'query_ids_sha256': hashlib.sha256(np.asarray(self.ids[start:stop]).tobytes()).hexdigest(),
                    'payload_identity': identity(payload), 'payload_sha256': digest(payload)}
        if any(marker.get(key) != val for key, val in expected.items()):
            raise ValueError(f'Shard {chunk} receipt or payload differs')
        j = row - start
        with np.load(payload, allow_pickle=False) as z:
            if not np.array_equal(z['query_id'], self.ids[start:stop]):
                raise ValueError(f'Shard {chunk} query IDs differ')
            available = np.asarray(z['channel_available'])
            if available.shape != (stop-start, 2) or not bool(available[j, 0]):
                raise ValueError(f'Shard {chunk} channel availability differs')
            lists = []
            for ci, channel in enumerate(self.binding['channel_names']):
                for pi, provider in enumerate(self.binding['provider_names']):
                    for kind in ('raw', 'diverse'):
                        if not bool(available[j, ci]):
                            lists.append({'channel': channel, 'provider': provider, 'list': kind, 'status': 'missing', 'reason': '500 m context unavailable for this eligible capture; no search was applicable.'})
                            continue
                        count = int(z[f'{kind}_count'][j, ci, pi])
                        shortfall = int(z[f'{kind}_shortfall'][j, ci, pi])
                        if not 0 <= count <= self.k or shortfall != self.k-count:
                            raise ValueError(f'Shard {chunk} list count differs')
                        ids = np.asarray(z[f'{kind}_id'][j, ci, pi])
                        distances = np.asarray(z[f'{kind}_l2'][j, ci, pi])
                        if ids.shape != (self.k,) or distances.shape != (self.k,) or np.any(ids[:count] < 0) or not np.isfinite(distances[:count]).all() or np.any(distances[:count] < 0) or np.any(ids[count:] != -1) or not np.isnan(distances[count:]).all():
                            raise ValueError(f'Shard {chunk} list values differ')
                        lists.append({'channel': channel, 'provider': provider, 'list': kind, 'status': 'ready', 'shortfall': shortfall,
                                      'items': [{'capture_id': int(ids[i]), 'exact_l2': float(distances[i])} for i in range(count)]})
        return {'status': 'ready', 'capture_id': capture_id, 'chunk': chunk, 'lists': lists,
                'population': 'Eligible national anchors; completed shards only',
                'note': 'Distant visual analogues are comparisons, not walking routes, contiguous regions, or demonstrated human experience.'}

    def photos(self, capture_id: int, channel: str, provider: str, kind: str,
               partner_ids: list[int], cached_only: bool = True) -> dict:
        if len(partner_ids) > 8 or len(set(partner_ids)) != len(partner_ids):
            raise ValueError('Select at most eight distinct partners')
        query = self.query(capture_id)
        if query['status'] != 'ready':
            raise ValueError('Capture shard is not completed')
        selected = next((x for x in query['lists'] if x['channel'] == channel and x['provider'] == provider and x['list'] == kind), None)
        if selected is None or selected['status'] != 'ready':
            raise ValueError('Select a completed comparison list')
        allowed = {x['capture_id'] for x in selected['items']}
        if not set(partner_ids).issubset(allowed):
            raise ValueError('Photo partner outside selected saved list')
        loader = self.photo_loader
        if loader is None:
            try:
                from .package_a_atlas import retrieve_photos
            except ImportError:
                from package_a_atlas import retrieve_photos
            loader = retrieve_photos
        if not self.photo_slot.acquire(blocking=False):
            raise PhotoBusy('Another photograph request is running. Please retry shortly.')
        try:
            self.photo_cache.mkdir(parents=True, exist_ok=True)
            requested = [capture_id, *partner_ids]
            photos = loader(requested, self.photo_cache, cached_only=cached_only)
        finally:
            self.photo_slot.release()
        if set(photos) != set(requested):
            raise ValueError('Exact photo adapter omitted requested capture identity')
        return {'status': 'ready', 'cached_only': cached_only,
                'photographs': {str(k): v for k, v in photos.items()},
                'note': 'Exact canonical captures only; missing views are not substituted.'}


def handler(viewer: CatalogueViewer):
    class Handler(BaseHTTPRequestHandler):
        def end_headers(self):
            self.send_header('X-Robots-Tag', 'noindex, nofollow')
            super().end_headers()

        def send_json(self, code, obj):
            body = json.dumps(obj, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    body = HTML.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'")
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif url.path == '/api/status':
                    self.send_json(200, viewer.status())
                elif url.path == '/api/query':
                    params = parse_qs(url.query)
                    self.send_json(200, viewer.query(int(params['capture_id'][0])))
                elif url.path.startswith('/photos/images/'):
                    name = url.path.removeprefix('/photos/images/')
                    if not IMAGE_NAME.fullmatch(name):
                        raise ValueError('Invalid image name')
                    path = viewer.photo_cache / 'images' / name
                    if not path.is_file():
                        self.send_json(404, {'error': 'Exact cached image unavailable'})
                        return
                    body = path.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_json(404, {'error': 'Unknown route'})
            except (KeyError, ValueError, IndexError, OSError, json.JSONDecodeError) as exc:
                self.send_json(400, {'error': str(exc)})

        def do_POST(self):
            if urlsplit(self.path).path != '/api/photos':
                self.send_json(404, {'error': 'Unknown route'})
                return
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self.send_json(415, {'error': 'JSON request required'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Photo request exceeds 4 KB')
                data = json.loads(self.rfile.read(length))
                if type(data.get('cached_only', True)) is not bool:
                    raise ValueError('cached_only must be boolean')
                result = viewer.photos(int(data['capture_id']), str(data['channel']),
                                       str(data['provider']), str(data['list']),
                                       [int(x) for x in data.get('partner_ids', [])],
                                       cached_only=data.get('cached_only', True))
                self.send_json(200, result)
            except PhotoBusy as exc:
                self.send_json(429, {'error': str(exc)})
            except (KeyError, ValueError, IndexError, OSError, json.JSONDecodeError) as exc:
                self.send_json(400, {'error': str(exc)})

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--port', type=int, default=8768)
    args = p.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        p.error('Port must be 1024..65535')
    viewer = CatalogueViewer(args.root)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(viewer))
    print(f'Partial national A catalogue: http://127.0.0.1:{args.port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()

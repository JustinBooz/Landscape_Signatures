"""The retained-cell store: the Q = 64 row-seeded exterior cells of every cache row (the cells the fixed targets are built from), as int8
DINO.txt-aligned directions read from the verified teacher bundle copy. No extraction and no model: a re-read of existing teacher arrays.

  build    one bundle pass in cache row order (chunks of CHUNK rows, files grouped, parallel readers); per chunk the 2 x 2 band and image
           targets are REBUILT from the stored directions and compared with the cached fixed targets (a known answer; fp16 rounding bounds
           the difference), and the chunk's bytes are digested; resumable by chunk; immutable when complete
  open     memmap reader that refuses an incomplete or altered store (identity, size, per-chunk digests on demand, full digest at bind time)
Unit vectors: normalize(al_q) (al_s is a positive per-cell scale and drops out). The bundle's cell index is the identity map from cell slot
to grid cell (asserted per row), so the cache's grid indices address al_q directly. Positions and validity come from the cache itself."""
import hashlib, json, time
from pathlib import Path
import numpy as np
from .common import BUNDLE, BULK, sha_file, sha_array, save_json, load_json, now

Q, DIM, CHUNK = 64, 1024, 4096
STORE = BULK / 'cells_q64'


def paths(store=STORE): store = Path(store); return store / 'cells.int8.npy', store / 'identity.json'


class Bundle:
    def __init__(self):
        self.manifest_sha256 = sha_file(BUNDLE / 'manifest.json'); self.index_path = BUNDLE / 'teacher_index.json'; self.index_sha256 = sha_file(self.index_path)
        self.index = json.load(open(self.index_path)); self.cell_index = np.load(BUNDLE / 'derived/cell_index.npy', mmap_mode='r')

    def read(self, T, rows, cells, out, workers=8):
        """Fill out (len(rows), Q, DIM) int8 with al_q at the given grid cells (cells (len(rows), Q) int)."""
        from concurrent.futures import ThreadPoolExecutor
        by_file = {}
        for i, r in enumerate(rows):
            g = int(T.rows[r]); e = self.index[g]
            if e['observation_id'] != T.observation_id[r]: raise ValueError(f'bundle row {g}: observation identity differs from the cache')
            by_file.setdefault(e['file'], []).append((i, e['array_row'], g))
        ident = np.arange(self.cell_index.shape[1])
        def load(item):
            f, lst = item
            with np.load(BUNDLE / f) as z:
                for i, ar, g in lst:
                    if not np.array_equal(np.asarray(self.cell_index[g]), ident): raise ValueError(f'bundle row {g}: cell index is not the identity map')
                    out[i] = z[f'{ar}/al_q'][np.asarray(cells[i], np.int64)]
            return len(lst)
        with ThreadPoolExecutor(workers) as ex: n = sum(ex.map(load, by_file.items()))
        return dict(rows=int(n), files=int(len(by_file)))


def unit(q, ok=None):
    """int8 directions (..., Q, DIM) -> float32 unit vectors, zero where invalid."""
    v = np.asarray(q, np.float32); n = np.linalg.norm(v, axis=-1, keepdims=True); u = v / np.maximum(n, 1e-12)
    return u if ok is None else u * np.asarray(ok, np.float32)[..., None]


def targets_from(u, ok, cells, grid=33):
    """The fixed-target rule (biel_field.targets): image mean and 2 x 2 band means of unit cell vectors -> (y_img (n, DIM), y_bands (n, 4 DIM))."""
    okf = np.asarray(ok, np.float32); img = (u * okf[..., None]).sum(1) / np.maximum(okf.sum(1, keepdims=True), 1)
    r, c = np.asarray(cells) // grid, np.asarray(cells) % grid; band = (r >= grid // 2).astype(np.int64) * 2 + (c >= grid // 2).astype(np.int64); out = []
    for b in range(4):
        m = okf * (band == b); out.append((u * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1))
    return img, np.concatenate(out, -1)


def build(T, cells, cells_ok, log=print, store=STORE, workers=8, limit=None):
    """Build (or resume) the store for all T.n cache rows (limit: a bounded engineering prefix, labelled as such). Returns the identity."""
    arr_p, id_p = paths(store); arr_p.parent.mkdir(parents=True, exist_ok=True); n = T.n if limit is None else min(int(limit), T.n)
    rec = load_json(id_p) if id_p.exists() else None
    if rec is not None:
        if rec.get('rows_sha256') != sha_array(T.rows[:n]) or rec.get('cache_content_sha256') != T.content_sha256: raise ValueError('cell store refused: it was built for other rows or another cache')
        if rec.get('status') == 'complete': log('cells: store complete (immutable)'); return rec
    bd = Bundle()
    if rec is None:
        rec = dict(status='building', rows=int(n), rows_sha256=sha_array(T.rows[:n]), cache=T.cache_name, cache_content_sha256=T.content_sha256, bundle=str(BUNDLE), bundle_manifest_sha256=bd.manifest_sha256,
                   teacher_index_sha256=bd.index_sha256, shape=[int(n), Q, DIM], dtype='int8', chunk=CHUNK, chunks={}, bounded=limit is not None, started=now())
        np.lib.format.open_memmap(arr_p, mode='w+', dtype=np.int8, shape=(n, Q, DIM)).flush(); save_json(id_p, rec)
    mm = np.lib.format.open_memmap(arr_p, mode='r+'); t0 = time.time()
    for c0 in range(0, n, CHUNK):
        key = str(c0 // CHUNK)
        if key in rec['chunks']: continue
        rows = np.arange(c0, min(c0 + CHUNK, n)); buf = np.zeros((len(rows), Q, DIM), np.int8); t1 = time.time(); info = bd.read(T, rows, np.asarray(cells[rows]), buf, workers); rs = time.time() - t1
        ok = np.asarray(cells_ok[rows], bool); u = unit(buf, ok); img, bands = targets_from(u, ok, np.asarray(cells[rows], np.int64))
        di = float(np.abs(img - T.img(rows)).max()); db = float(np.abs(bands - T.bands(rows)).max())
        if di > 5e-3 or db > 5e-3: raise ValueError(f'cell store chunk {key}: rebuilt targets differ from the cached fixed targets (image {di:.2e}, bands {db:.2e})')
        mm[rows] = buf; mm.flush(); rec['chunks'][key] = dict(rows=[int(rows[0]), int(rows[-1]) + 1], sha256=hashlib.sha256(buf.tobytes()).hexdigest(), max_abs_image=di, max_abs_bands=db, read_s=round(rs, 2), files=info['files'])
        save_json(id_p, rec)
        if int(key) % 8 == 0: log(f'cells: chunk {key} ({rows[-1] + 1}/{n} rows, {(rows[-1] + 1) / max(time.time() - t0, 1e-9):.0f} rows/s, rebuilt-target max diff {max(di, db):.1e})')
    del mm
    rec.update(status='complete', finished=now(), seconds=round(time.time() - t0, 1), store_sha256=sha_file(arr_p), max_abs_image=max(v['max_abs_image'] for v in rec['chunks'].values()), max_abs_bands=max(v['max_abs_bands'] for v in rec['chunks'].values()))
    save_json(id_p, rec); log(f"cells: complete ({n} rows, {rec['seconds']:.0f} s)"); return rec


class Store:
    """Read-only access; refuses an incomplete, resized or (at bind time, `verify=True`) altered store."""
    def __init__(self, T, store=STORE, verify=False):
        arr_p, id_p = paths(store); self.rec = load_json(id_p)
        if self.rec.get('status') != 'complete': raise ValueError('cell store incomplete')
        if self.rec['rows_sha256'] != sha_array(T.rows[:self.rec['rows']]) or self.rec['cache_content_sha256'] != T.content_sha256: raise ValueError('cell store refused: rows or cache differ')
        if verify and sha_file(arr_p) != self.rec['store_sha256']: raise ValueError('cell store refused: its bytes differ from the recorded digest')
        self.q = np.load(arr_p, mmap_mode='r')
        if tuple(self.q.shape) != tuple(self.rec['shape']): raise ValueError('cell store refused: shape differs')
        self.identity = dict(store=str(arr_p), store_sha256=self.rec['store_sha256'], rows=self.rec['rows'], bounded=self.rec.get('bounded', False), bundle_manifest_sha256=self.rec['bundle_manifest_sha256'])

    def verify_chunk(self, key):
        c = self.rec['chunks'][str(key)]; a, b = c['rows']
        if hashlib.sha256(np.ascontiguousarray(self.q[a:b]).tobytes()).hexdigest() != c['sha256']: raise ValueError(f'cell store chunk {key} altered')

    def directions(self, rows): return np.asarray(self.q[np.asarray(rows, np.int64)])

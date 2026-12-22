"""Feature adapter, revision r4 (review findings F5 / D4 closed in r2; camera fields and query provenance bound since r3 / r4).

Every teacher shard actually read is authenticated against the verified bundle manifest's per-file sha256 BEFORE its rows are used (the manifest
itself is bound by biel_visual_graph.common.EXPECTED). A capture record stores, per view, the shard path and its trusted digest, the observation
id, bundle row, the int8 cell digest, shape and dtype; the record carries the generation name. A TokenCache keeps an index (capture -> record
sha256, generation, shard digests) written at materialisation; reuse of an existing record requires the record bytes to match the index and
the index's shard digests to be the trusted ones; `read` re-checks shapes, dtypes and support. Anything else fails closed."""
import json, os
from pathlib import Path
import numpy as np
from .common import GRID, D_FEAT, BUNDLE, BUNDLE_INDEX, save_npz, save_json, load_json, sha_array, sha_file, now

POS = np.stack(np.meshgrid(np.arange(GRID) / (GRID - 1), np.arange(GRID) / (GRID - 1), indexing='ij'), -1).reshape(-1, 2).astype(np.float32)
GENERATION = 'cloud_biel_full_20261005'; RECORD_VERSION = 3; N = GRID * GRID   # v3: heading_source (query provenance) per view
RECORD_KEYS = ('Q', 'S', 'pos', 'heading', 'face', 'hfov', 'heading_source', 'provider', 'observation_id', 'bundle_row', 'al_sha256', 'provider_view', 'shard', 'shard_sha256', 'generation', 'record_version')


def unit(al_q):
    v = np.asarray(al_q, np.float32); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class BundleFeatures:
    """Reads (int8 cells, support, digest, shard identity) of bundle rows, authenticating each shard file once per process against the bundle manifest."""
    def __init__(self, bundle=None):
        if bundle is None:
            import sys; from .common import LANE; sys.path.insert(0, str(LANE))
            from biel_visual_graph import archive as AR
            bundle = AR.Bundle(index_npz=BUNDLE_INDEX if Path(BUNDLE_INDEX).exists() else None)
        self.b = bundle; self.trusted = {k: v['sha256'] for k, v in json.loads((BUNDLE / 'manifest.json').read_text())['files'].items()}; self._ok = {}

    def shard_path(self, fi): return self.b.files[fi]

    def authenticate(self, fi):
        """Trusted digest of shard fi after hashing the file; a missing manifest entry or a digest mismatch refuses the shard."""
        rel = self.shard_path(fi)
        if rel in self._ok: return self._ok[rel]
        if rel not in self.trusted: raise ValueError(f'shard {rel} is not in the bundle manifest: refused')
        h = sha_file(BUNDLE / rel)
        if h != self.trusted[rel]: raise ValueError(f'shard {rel} differs from its trusted digest: refused')
        self._ok[rel] = h; return h

    def rows(self, bundle_rows, observation_ids=None):
        """{bundle_row: dict(Q int8 (1089, D), S bool (1089,), al_sha256, shard, shard_sha256)}; identity checked when ids are given."""
        br = np.asarray(bundle_rows, np.int64); out = {}; files = {}
        for i, r in enumerate(br): files.setdefault(int(self.b.file_of[r]), []).append((int(r), None if observation_ids is None else observation_ids[i]))
        for fi, items in files.items():
            h = self.authenticate(fi)
            with np.load(BUNDLE / self.shard_path(fi), allow_pickle=False) as z:
                for r, oid in items:
                    if oid is not None and self.b.obs[r] != oid: raise ValueError(f'bundle row {r}: observation identity differs')
                    pre = f'{int(self.b.array_row[r])}/'; q = np.asarray(z[pre + 'al_q'], np.int8); s = np.asarray(z[pre + 'support33'], np.float32).reshape(-1) >= 0.5
                    if q.shape != (N, D_FEAT) or s.shape != (N,): raise ValueError(f'bundle row {r}: unexpected shapes {q.shape} {s.shape}')
                    out[r] = dict(Q=q, S=s, al_sha256=sha_array(q), shard=self.shard_path(fi), shard_sha256=h)
        return out


def capture_record(views_df, feats):
    """One capture's views as plain arrays (unicode / numeric only), views ordered by provider_view."""
    v = views_df.sort_values('provider_view'); S_ = lambda col: np.array([str(x) for x in col], dtype=str); rows = [feats[int(r)] for r in v.bundle_row]
    return dict(Q=np.stack([f['Q'] for f in rows]), S=np.stack([f['S'] for f in rows]), pos=POS, heading=np.asarray(v.heading_rad.astype(float).values, np.float64), face=np.asarray(v.face_deg.astype(float).values, np.float64), hfov=np.asarray(v.hfov_deg.astype(float).values, np.float64), heading_source=S_(v.heading_source) if 'heading_source' in v else S_(['unrecorded'] * len(v)),
                provider=S_(v.provider), observation_id=S_(v.observation_id), bundle_row=np.asarray(v.bundle_row.values, np.int64), al_sha256=S_([f['al_sha256'] for f in rows]), provider_view=S_(v.provider_view), shard=S_([f['shard'] for f in rows]), shard_sha256=S_([f['shard_sha256'] for f in rows]),
                generation=np.array(GENERATION), record_version=np.array(RECORD_VERSION))


def check_record(rec, capture=None, views=None, trusted=None):
    """Structural and identity checks of a record: keys, shapes, dtypes, support, generation, and (when given) the manifest views and trusted shard digests."""
    miss = [k for k in RECORD_KEYS if k not in rec]
    if miss: raise ValueError(f'cache record {capture}: missing {miss}')
    V = rec['S'].shape[0]; D = rec['Q'].shape[-1] if rec['Q'].ndim == 3 else 0   # the feature width is the record's own (1024 for the bundle; synthetic worlds are narrower); the bundle reader enforces D_FEAT
    if D == 0 or rec['Q'].shape != (V, N, D) or rec['Q'].dtype != np.int8 or rec['S'].shape != (V, N) or rec['S'].dtype != bool or rec['pos'].shape != (N, 2): raise ValueError(f'cache record {capture}: wrong shapes / dtypes')
    if str(rec['generation']) != GENERATION or int(rec['record_version']) != RECORD_VERSION: raise ValueError(f'cache record {capture}: generation / version differ')
    if not all(0 < int(s.sum()) <= N for s in rec['S']): raise ValueError(f'cache record {capture}: a view without retained cells')
    for q, h in zip(rec['Q'], rec['al_sha256']):
        if sha_array(q) != str(h): raise ValueError(f'cache record {capture}: cell digest differs')
    if not np.array_equal(rec['pos'], POS): raise ValueError(f'cache record {capture}: query lattice differs from the fixed lattice')
    if views is not None:
        v = views.sort_values('provider_view')
        if list(map(str, rec['observation_id'])) != [str(x) for x in v.observation_id] or list(map(int, rec['bundle_row'])) != [int(x) for x in v.bundle_row]: raise ValueError(f'cache record {capture}: observation ids / bundle rows differ from the manifest')
        same = lambda a, b: np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-9)   # NaN-aware equality of camera fields
        for key, col in (('heading', 'heading_rad'), ('face', 'face_deg'), ('hfov', 'hfov_deg')):
            if not same(np.asarray(rec[key], float), np.asarray(v[col].astype(float).values, float)): raise ValueError(f'cache record {capture}: {key} differs from the manifest camera record: refused')
        if list(map(str, rec['provider'])) != [str(x) for x in v.provider] or list(map(str, rec['provider_view'])) != [str(x) for x in v.provider_view]: raise ValueError(f'cache record {capture}: provider / view labels differ from the manifest')
        if 'heading_source' in v and list(map(str, rec['heading_source'])) != [str(x) for x in v.heading_source]: raise ValueError(f'cache record {capture}: heading_source (query provenance) differs from the manifest: refused')
    if trusted is not None:
        for sh, h in zip(rec['shard'], rec['shard_sha256']):
            if trusted.get(str(sh)) != str(h): raise ValueError(f'cache record {capture}: shard digest is not the trusted one')
    return True


class TokenCache:
    """Per-capture npz records plus cache_index.json (capture -> record sha256, shards). Records are reused only when their bytes match the index."""
    def __init__(self, root, lru=64):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True); self._lru = {}; self._n = lru; self.index_path = self.root / 'cache_index.json'
        self.index = load_json(self.index_path) if self.index_path.exists() else dict(generation=GENERATION, record_version=RECORD_VERSION, records={})

    def path(self, capture): return self.root / capture[:2] / f'{capture}.npz'
    def has(self, capture): return capture in self.index['records'] and self.path(capture).exists()

    def write(self, capture, rec):
        arrays = {k: np.asarray(v) for k, v in rec.items() if k != 'X'}; bad = [k for k, a in arrays.items() if a.dtype == object]
        if bad: raise ValueError(f'cache record holds object arrays {bad}: convert to unicode / numeric arrays')
        check_record(arrays, capture); save_npz(self.path(capture), **arrays); self._lru.pop(capture, None)
        self.index['records'][capture] = dict(sha256=sha_file(self.path(capture)), shards={str(s): str(h) for s, h in zip(arrays['shard'], arrays['shard_sha256'])}, views=int(arrays['S'].shape[0]), written=now()); save_json(self.index_path, self.index)

    def verify(self, capture, views=None, trusted=None):
        """The record's bytes match the index entry, and the record passes check_record (with manifest views / trusted shards when given)."""
        ent = self.index['records'].get(capture)
        if ent is None or not self.path(capture).exists(): raise ValueError(f'cache record {capture}: absent or not indexed')
        if sha_file(self.path(capture)) != ent['sha256']: raise ValueError(f'cache record {capture}: bytes differ from the cache index (changed or corrupt): refused')
        with np.load(self.path(capture), allow_pickle=False) as z: rec = {k: z[k] for k in z.files}
        check_record(rec, capture, views, trusted); return ent['sha256']

    def read(self, capture):
        """Record with X = unit(Q) derived on read; structural checks on every read; a small LRU."""
        if capture in self._lru: return self._lru[capture]
        if capture not in self.index['records']: raise ValueError(f'cache record {capture}: not in the cache index')
        with np.load(self.path(capture), allow_pickle=False) as z: rec = {k: z[k] for k in z.files}
        check_record(rec, capture); rec['X'] = unit(rec['Q'])
        if len(self._lru) >= self._n: self._lru.pop(next(iter(self._lru)))
        self._lru[capture] = rec; return rec

    def materialise(self, captures, views, feats_reader, log=print):
        """Write missing captures from the authenticated bundle; verify existing ones against the index, the manifest views and the trusted shard
        digests (fail closed on any difference). Returns (written, verified)."""
        todo = [c for c in captures if not self.has(c)]; present = [c for c in captures if self.has(c)]; vw = views[views.source_capture_group.isin(todo)]
        if len(todo):
            feats = feats_reader.rows(vw.bundle_row.values, vw.observation_id.values)
            for c, g in vw.groupby('source_capture_group'): self.write(c, capture_record(g, feats))
        trusted = getattr(feats_reader, 'trusted', None)
        for c in present: self.verify(c, views[views.source_capture_group == c], trusted)
        log(f'token cache: {len(todo)} captures written, {len(present)} verified'); return len(todo), len(present)

    def digest(self, captures):
        """{capture: record sha256} from the index after verifying each record's bytes (no unverified reuse)."""
        return {c: self.verify(c) for c in captures}

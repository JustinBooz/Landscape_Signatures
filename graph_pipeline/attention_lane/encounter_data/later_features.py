"""Versioned feature adapter of the later Apple dataset (apple_later_20261026): the new store's own trust root (<out>/teacher/manifest.json: sha256 per
checkpoint file, bound to the recipe / driver binding) and a reader with the SAME row contract as encounter_field.features.BundleFeatures.rows
({bundle_row: dict(Q int8 (1089, D), S bool (1089,), al_sha256, shard, shard_sha256)}), so the accepted r4 cache / admission / preflight code consumes
the later captures unchanged. bundle_row of a later view = its position in teacher_index.json (a NEW index space; never the r4 bundle's rows). The r4
reader and its hardcoded trust root are not modified.

Recipe d2 (Codex d1 final review F3): the store is opened only against an EXPECTED identity taken from the authenticated teacher stage (manifest
digest, dataset, index digest; common.authenticate_upstream + the recipe's compatibility pins), compared BEFORE any digest inside the manifest is
trusted; and the merged token cache carries its own per-capture provenance (ProvenancedCache) binding every record to its dataset, store manifest and
merged-index mapping, verified on every read and resume, because the accepted r4 TokenCache stamps every record with its fixed generation label."""
import json, os
from pathlib import Path
import numpy as np
from .common import DATASET, sha_file, sha_array, load_json, save_json, now

R4_DATASET = 'cloud_biel_full_20261005'


def expected_identity(tea, auth):
    """The later store identity a reader must find, from the AUTHENTICATED teacher record (its receipt's manifest output digest must equal the record's
    manifest_sha256)."""
    m = tea.get('manifest_sha256')
    if not m or auth['outputs'].get('manifest') != m: raise ValueError('teacher record and its authenticated receipt name different store manifests: refused')
    return dict(manifest_sha256=m, dataset=tea.get('dataset'), teacher_index_sha256=tea.get('teacher_index_sha256'))

N = 33 * 33


class LaterBundle:
    """The later teacher store: index (observation id -> checkpoint file / array row / status) and per-file digests, authenticated on first use.
    `expected` (required) = expected_identity(...): the manifest file must be byte-identical to the expected digest before its contents are trusted."""
    def __init__(self, root, expected=None):
        if not expected or not expected.get('manifest_sha256'): raise ValueError('LaterBundle requires the expected (authenticated) store manifest identity')
        self.root = Path(root); h = sha_file(self.root / 'manifest.json')
        if h != expected['manifest_sha256']: raise ValueError(f'later store manifest {h[:12]} differs from the expected authenticated manifest {expected["manifest_sha256"][:12]}: refused')
        self.man = load_json(self.root / 'manifest.json')
        if self.man.get('status') != 'complete' or self.man.get('dataset') != DATASET or expected.get('dataset') != DATASET: raise ValueError('later teacher store is not a complete store of this dataset')
        if expected.get('teacher_index_sha256') and expected['teacher_index_sha256'] != self.man['teacher_index_sha256']: raise ValueError('later teacher index digest differs from the expected identity: refused')
        self.identity = dict(dataset=DATASET, manifest_sha256=h, teacher_index_sha256=self.man['teacher_index_sha256'])
        if sha_file(self.root / 'teacher_index.json') != self.man['teacher_index_sha256']: raise ValueError('later teacher index differs from its manifest digest')
        self.index = load_json(self.root / 'teacher_index.json'); self.by_obs = {e['observation_id']: i for i, e in enumerate(self.index)}; self.trusted = {k: v['sha256'] for k, v in self.man['files'].items() if k.endswith('.npz')}; self._ok = {}

    def authenticate(self, rel):
        if rel in self._ok: return self._ok[rel]
        if rel not in self.trusted: raise ValueError(f'checkpoint {rel} is not in the store manifest: refused')
        h = sha_file(self.root / rel)
        if h != self.trusted[rel]: raise ValueError(f'checkpoint {rel} differs from its trusted digest: refused')
        self._ok[rel] = h; return h

    def row_of(self, observation_id): return self.by_obs[observation_id]
    def status(self, observation_id): return self.index[self.by_obs[observation_id]]['status']

    def npz_row(self, r, keys):
        e = self.index[int(r)]; self.authenticate(e['file']); pre = f'{int(e["array_row"])}/'
        with np.load(self.root / e['file'], allow_pickle=False) as z: return {k: z[pre + k] for k in keys if pre + k in z.files}

    def rows(self, bundle_rows, observation_ids=None):
        """BundleFeatures.rows contract over the later index: int8 aligned cells, support >= 0.5, cell digest, checkpoint identity; a mask-excluded row has no cells and raises."""
        out = {}
        for i, r in enumerate(np.asarray(bundle_rows, np.int64)):
            e = self.index[int(r)]
            if observation_ids is not None and e['observation_id'] != observation_ids[i]: raise ValueError(f'later row {r}: observation identity differs')
            if e['status'] != 'measured': raise ValueError(f'later row {r}: no teacher cells (status {e["status"]})')
            z = self.npz_row(r, ['al_q', 'support33']); q = np.asarray(z['al_q'], np.int8); s = np.asarray(z['support33'], np.float32).reshape(-1) >= 0.5
            if q.shape != (N, 1024) or s.shape != (N,): raise ValueError(f'later row {r}: unexpected shapes {q.shape} {s.shape}')
            out[int(r)] = dict(Q=q, S=s, al_sha256=sha_array(q), shard=e['file'], shard_sha256=self.trusted[e['file']])
        return out


class MergedFeatures:
    """One reader over both populations for encounter_field.features.TokenCache.materialise: bundle rows below `offset` go to the r4 BundleFeatures reader,
    rows at or above it (later views, bundle_row = offset + later index) to the LaterBundle; `trusted` is the union of both trust roots (distinct shard paths)."""
    def __init__(self, r4_reader, later, offset):
        self.r4, self.later, self.offset = r4_reader, later, int(offset); self.trusted = dict(r4_reader.trusted, **later.trusted)

    def rows(self, bundle_rows, observation_ids=None):
        br = np.asarray(bundle_rows, np.int64); lo = br < self.offset; out = {}
        if lo.any(): out.update(self.r4.rows(br[lo], None if observation_ids is None else np.asarray(observation_ids)[lo]))
        if (~lo).any():
            later = self.later.rows(br[~lo] - self.offset, None if observation_ids is None else np.asarray(observation_ids)[~lo])
            out.update({int(r) + self.offset: v for r, v in later.items()})
        return out


class ProvenancedCache:
    """Per-capture provenance over the accepted r4 TokenCache (unmodified): <root>/provenance.json maps each capture record to its dataset (r4
    cloud_biel_full_20261005 for bundle rows below the offset, apple_later_20261026 at or above it), that dataset's store-manifest digest, the merged
    index mapping of every view (observation id, merged bundle row, dataset row = bundle row - offset for later rows) and the record digest. Written
    when a record is materialised, verified on every read and on resume (a record whose bytes, dataset, store or mapping differ refuses). The
    record-internal `generation` field of the r4 TokenCache is its fixed FORMAT label and is never used as lineage."""
    SCHEMA = 'encounter-data-cache-provenance-v1'

    def __init__(self, cache, views, offset, stores):
        self.c = cache; self.views = views; self.offset = int(offset); self.stores = stores; self.path = Path(cache.root) / 'provenance.json'
        self.prov = load_json(self.path) if self.path.exists() else dict(schema=self.SCHEMA, offset=self.offset, stores=stores, records={})
        if self.prov.get('schema') != self.SCHEMA or self.prov.get('offset') != self.offset or self.prov.get('stores') != stores: raise ValueError('cache provenance names another offset / store identity: refused (new cache root)')

    def _entry(self, capture):
        g = self.views[self.views.source_capture_group == capture]; br = g.bundle_row.to_numpy(np.int64); later = br >= self.offset
        if later.any() and not later.all(): raise ValueError(f'capture {capture} mixes datasets: refused')
        ds = DATASET if later.all() else R4_DATASET
        return dict(record_sha256=self.c.index['records'][capture]['sha256'], dataset=ds, store_manifest_sha256=self.stores[ds], views=[dict(observation_id=str(o), bundle_row=int(b), dataset_row=int(b - self.offset) if ds == DATASET else int(b)) for o, b in zip(g.observation_id, br)])

    def materialise(self, captures, views, reader, log=print):
        new = [c for c in captures if not self.c.has(c)]; w, v = self.c.materialise(captures, views, reader, log)
        for c in captures:
            e = self._entry(c)
            if c in new or c not in self.prov['records']: self.prov['records'][c] = dict(e, written=now())
            else: self.verify(c)
        save_json(self.path, self.prov); return w, v

    def verify(self, capture):
        ent = self.prov['records'].get(capture)
        if ent is None: raise ValueError(f'cache record {capture}: no provenance entry: refused')
        e = self._entry(capture)
        if {k: ent[k] for k in e} != e: raise ValueError(f'cache record {capture}: provenance (dataset / store / mapping / record digest) differs: refused')
        if sha_file(self.c.path(capture)) != ent['record_sha256']: raise ValueError(f'cache record {capture}: bytes differ from the provenance digest: refused')
        return ent

    def read(self, capture): self.verify(capture); return self.c.read(capture)
    def __getattr__(self, k): return getattr(self.c, k)

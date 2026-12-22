"""The finished C model's exact input (Q = 64 row-seeded exterior cells of the native 33 x 33 grid, unit DINO.txt-aligned directions,
positions, validity, 42-dim relation profile) for archived rows and for uploads.

Archived rows: the cached cells / validity / positions and relation labels of prod_geo_detached and the joint field's cell store (int8 al_q at
the cached cells) - stages.adapter_inputs' construction, reproduced on arrays loaded once (no SCTable).
Uploads: the frozen teacher_adapter.one_tensors (with the bundle's place_model snapshot) turns a fresh teacher result into the derived per-cell
arrays; biel_field.evaluate.query_cells selects the Q cells with the upload's seed row (decode.upload_seed_row); biel_field.model.part_geometry
and biel_field_ms_r3.relations.relation_profiles give the profile; dtypes follow the cache (positions float16, relation labels int8, part
geometry float16), so an archived row run through this route reproduces its cached input (tested)."""
import sys
from pathlib import Path
import numpy as np
from .common import REPO, BUNDLE, CACHE, CELL_STORE, EXPECTED, sha_file, sha_array, load_json

_TA = None


def teacher_adapter():
    """The frozen conversion module with the bundle's place_model snapshot pre-imported (dataset, train, model)."""
    global _TA
    if _TA is None:
        import importlib.util
        snap = BUNDLE / 'source/place_model'
        for name in ('model', 'dataset', 'train'):
            if name in sys.modules and not str(getattr(sys.modules[name], '__file__', '')).startswith(str(snap)): raise RuntimeError(f'a different module named {name} is already imported')
        sys.path.insert(0, str(snap))
        for name in ('model', 'dataset', 'train'):
            spec = importlib.util.spec_from_file_location(name, snap / f'{name}.py'); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
        for p in (str(REPO / 'scripts/cloud/biel'), str(REPO / 'graph_pipeline/attention_lane')):
            if p not in sys.path: sys.path.append(p)
        import teacher_adapter as TA
        if not str(TA.M.__file__).startswith(str(snap)): raise RuntimeError('teacher_adapter did not bind the place_model snapshot')
        _TA = TA
    return _TA


def derive(res, source='upload'):
    """Fresh teacher result -> the derived arrays of the bundle's conversion (one row): e_cell, pos, tier, part labels, pair relations."""
    TA = teacher_adapter(); r = dict(res); r.setdefault('status', 'measured')
    T = TA.one_tensors(r, dict(source=source, fov_variant=None), 0)
    return {k: np.asarray(T[k][0]) for k in ('e_cell', 'pos', 'tier', 'normal', 'horizon', 'part_labels', 'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention', 'logd')}


def select_cells(seed_row, e_cell, Q=64):
    import torch
    from biel_field.evaluate import query_cells
    top, ok = query_cells([int(seed_row)], torch.as_tensor(np.asarray(e_cell, bool)[None]), Q); return top[0].numpy().astype(np.int64), ok[0].numpy().astype(bool)


def profile(der):
    """42-dim relation profile with the cache's dtypes (relations int8, part geometry float16)."""
    import torch
    from biel_field.model import part_geometry
    from biel_field_ms_r3.relations import relation_profiles
    b = dict(part_labels=torch.as_tensor(np.asarray(der['part_labels'], np.int64)[None]), e_cell=torch.as_tensor(np.asarray(der['e_cell'], bool)[None]), cell_index=torch.arange(1089)[None])
    pg = part_geometry(b).numpy().astype(np.float16); rel = np.stack([der['rel_depth'], der['rel_occl'], der['rel_touch']], -1).astype(np.int8)[None]
    return relation_profiles(rel, np.asarray(der['pair_a'])[None].astype(np.int8), np.asarray(der['pair_b'])[None].astype(np.int8), pg)[0], dict(relations=rel[0], part_geometry=pg[0])


def model_input(al_q, der, seed_row, Q=64):
    """(u (Q, 1024), pos (Q, 2), ok (Q,), rel (42,)) float32 / bool for an analysed image and its selection row."""
    cells, ok = select_cells(seed_row, der['e_cell'], Q); q = np.asarray(al_q)[cells]
    v = q.astype(np.float32); u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12) * ok[:, None].astype(np.float32)
    pos = np.asarray(der['pos'])[cells].astype(np.float16).astype(np.float32); rel, parts = profile(der)
    return dict(u=u, pos=pos, ok=ok, rel=rel.astype(np.float32), cells=cells, seed_row=int(seed_row), parts=parts)


class Archived:
    """Cached model inputs of the reference rows (cache order). Refuses a cache or cell store that differs from the bound identities."""
    def __init__(self, verify_store=False):
        import biel_field.codes as CD
        from biel_field_ms_r3.relations import relation_profiles
        C = CD.Cache(CACHE).load(['rows', 'cells', 'cells_ok', 'pos', 'relations', 'pair_a', 'pair_b', 'part_geometry'])
        content = C.get('content_sha256') or C['manifest'].get('content_sha256'); self.rows = np.asarray(C['rows'], np.int64)
        if content != EXPECTED['cache_content'] or sha_array(self.rows) != EXPECTED['rows']: raise ValueError('model inputs refused: cache identity differs')
        self.cells, self.ok, self.pos = np.asarray(C['cells']), np.asarray(C['cells_ok'], bool), np.asarray(C['pos'])
        self.rel = relation_profiles(C['relations'], C['pair_a'], C['pair_b'], C['part_geometry'])
        rec = load_json(CELL_STORE / 'identity.json')
        if rec.get('status') != 'complete' or rec['rows_sha256'] != EXPECTED['rows'] or rec['cache_content_sha256'] != content or rec['store_sha256'] != EXPECTED['cell_store']: raise ValueError('cell store refused: identity differs')
        p = CELL_STORE / 'cells.int8.npy'
        if verify_store and sha_file(p) != rec['store_sha256']: raise ValueError('cell store refused: bytes differ from the recorded digest')
        self.q = np.load(p, mmap_mode='r')
        if tuple(self.q.shape) != tuple(rec['shape']): raise ValueError('cell store refused: shape differs')
        self.identity = dict(cache_content_sha256=content, rows_sha256=EXPECTED['rows'], cell_store_sha256=rec['store_sha256'], store_bytes_verified_now=bool(verify_store))

    def inputs(self, i):
        q = np.asarray(self.q[int(i)]); ok = self.ok[int(i)]; v = q.astype(np.float32); u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12) * ok[:, None].astype(np.float32)
        return dict(u=u, pos=np.asarray(self.pos[int(i)], np.float32), ok=ok.astype(bool), rel=np.asarray(self.rel[int(i)], np.float32), cells=np.asarray(self.cells[int(i)], np.int64), seed_row=int(self.rows[int(i)]))

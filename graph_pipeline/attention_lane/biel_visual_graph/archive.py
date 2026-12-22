"""Read-only access to the archived Biel reference: the eligible population's identities (one table, cache row order) and each row's stored
teacher outputs in the graph-input form (graph.build's dict). No extraction and no model: re-reads of the verified bundle.

Reference table: the 220,105 rows of the campaign-2 cache prod_geo_detached (train + validation only; the cache refuses any other split), with
the capture-time sidecar (observation id, provider, LV95 camera position, capture time, provider x day campaign), the cache's capture /
block / split codes and, from the images ledger, the canonical pixel digest and the stored JPEG location (served as originals; never exposed as
paths). The bundle's teacher index maps each row (the bundle's global row) to its checkpoint file and array row."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from .common import BUNDLE, CACHE, SC_OUT, IMAGES, EXPECTED, sha_file, sha_array, load_json

LEDGER_COLS = ['observation_id', 'pixel_sha256', 'jpeg_sha256', 'payload_archive', 'payload_offset', 'payload_size', 'stored_width', 'stored_height', 'source', 'provider_view', 'image_type', 'license', 'fov_source']


def reference_table(log=print):
    """The eligible reference population (DataFrame, cache row order) and its identity record. Fails closed on any identity mismatch."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1]))
    import biel_field.codes as CD
    c = CD.Cache(CACHE)
    if not c.complete(): raise ValueError('cache incomplete')
    C = c.load(['rows', 'capture', 'block', 'split', 'provider', 'coords_ok'])
    rows = np.asarray(C['rows'], np.int64); content = C.get('content_sha256') or C['manifest'].get('content_sha256')
    if content != EXPECTED['cache_content'] or sha_array(rows) != EXPECTED['rows']: raise ValueError('reference refused: cache identity differs from the bound cache')
    if not set(np.unique(C['split']).tolist()) <= {0, 1}: raise ValueError('reference refused: a row outside train / validation (outer test sealed)')
    sp = SC_OUT / 'inputs/capture_time_sidecar.parquet'; sm = load_json(sp.with_suffix('.json'))
    if sha_file(sp) != sm['sidecar_sha256'] or sm['rows_sha256'] != EXPECTED['rows']: raise ValueError('reference refused: capture-time sidecar differs from its record')
    sc = pd.read_parquet(sp)
    if not np.array_equal(sc.row.values, rows): raise ValueError('sidecar rows differ from the cache')
    led = pd.read_parquet(IMAGES, columns=LEDGER_COLS)
    if not led.observation_id.is_unique: raise ValueError('images ledger: observation ids are not unique')
    led = led.set_index('observation_id').reindex(sc.observation_id.values)
    part = pd.read_parquet(BUNDLE / 'metadata/partition.parquet', columns=['observation_id', 'global_index', 'pixel_sha256', 'source_capture_group']).set_index('global_index').reindex(rows)
    if not np.array_equal(part.observation_id.values, sc.observation_id.values): raise ValueError('bundle partition rows differ from the sidecar')
    if not np.array_equal(part.pixel_sha256.values, led.pixel_sha256.values): raise ValueError('ledger pixel digests differ from the bundle partition')
    T = pd.DataFrame(dict(row=rows, observation_id=sc.observation_id.values, provider=sc.provider.values, camera_e=sc.camera_e.values, camera_n=sc.camera_n.values, captured_at=sc.captured_at.astype(str).values,
                          campaign_key=sc.campaign_key.values, campaign_date_known=sc.campaign_date_known.values.astype(bool), capture=np.asarray(C['capture'], np.int64), block=np.asarray(C['block'], np.int64),
                          split=np.asarray(C['split'], np.int64), source_capture_group=part.source_capture_group.astype(str).values))
    for col in LEDGER_COLS[1:]: T[col] = led[col].values
    miss = int(T.payload_archive.isna().sum())
    ident = dict(rows=int(len(T)), rows_sha256=EXPECTED['rows'], cache_content_sha256=content, sidecar_sha256=sm['sidecar_sha256'], images_ledger_size=Path(IMAGES).stat().st_size,
                 splits=dict(train=int((T.split == 0).sum()), validation=int((T.split == 1).sum())), outer_test_rows=0, ledger_missing=miss, captures=int(T.capture.nunique()), campaigns=int(T.campaign_key.nunique()),
                 providers=T.provider.value_counts().to_dict())
    log(f'reference: {len(T)} rows, {ident["captures"]} captures, {ident["campaigns"]} campaigns, ledger missing {miss}')
    return T, ident


class Bundle:
    """The verified teacher bundle: checkpoint file and array row of every bundle row, derived arrays as memmaps."""
    DERIVED = ('e_cell', 'part_labels', 'tier', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention', 'pair_a', 'pair_b')

    def __init__(self, index_npz=None, verify=True):
        if verify:
            if sha_file(BUNDLE / 'manifest.json') != EXPECTED['bundle_manifest']: raise ValueError('bundle manifest differs from the bound identity')
        if index_npz is not None and Path(index_npz).exists():
            z = np.load(index_npz, allow_pickle=False); self.files = z['files'].tolist(); self.file_of = z['file_of']; self.array_row = z['array_row']; self.obs = z['observation_id']
        else:
            if verify and sha_file(BUNDLE / 'teacher_index.json') != EXPECTED['teacher_index']: raise ValueError('teacher index differs from the bound identity')
            idx = json.load(open(BUNDLE / 'teacher_index.json')); files = sorted({e['file'] for e in idx}); fi = {f: i for i, f in enumerate(files)}
            self.files = files; self.file_of = np.array([fi[e['file']] for e in idx], np.int32); self.array_row = np.array([e['array_row'] for e in idx], np.int16)
            self.obs = np.array([e['observation_id'] for e in idx])
            if index_npz is not None: np.savez(index_npz, files=np.array(files), file_of=self.file_of, array_row=self.array_row, observation_id=self.obs)
        self.d = {k: np.load(BUNDLE / f'derived/{k}.npy', mmap_mode='r') for k in self.DERIVED}

    def npz_row(self, r, keys):
        pre = f'{int(self.array_row[r])}/'
        with np.load(BUNDLE / self.files[int(self.file_of[r])], allow_pickle=False) as z: return {k: z[pre + k] for k in keys}

    def teacher_row(self, r, observation_id=None, light=False):
        """graph.build input of bundle row r (light: only what retrieval indexing needs)."""
        if observation_id is not None and self.obs[r] != observation_id: raise ValueError(f'bundle row {r}: observation identity differs')
        keys = ['al_q', 'support33', 'labels'] + ([] if light else ['E', 'U', 'C', 'invalid', 'recomputed_mask_scores', 'biel_atom_ids', 'biel_atom_values', 'cell_depth', 'cell_valid', 'node_tier', 'node_dist'])
        z = self.npz_row(r, keys); lab = z['labels'][1].astype(np.int64); slot = np.where(lab == 255, -1, lab)
        dl = np.asarray(self.d['part_labels'][r])
        if not np.array_equal(dl, slot): raise ValueError(f'bundle row {r}: derived layer-12 part labels differ from the checkpoint')
        t = dict(al_q=z['al_q'], support33=z['support33'], slot=slot, row=int(r))
        if light: return t
        t.update(E=z['E'], U=z['U'], C=z['C'], invalid=z['invalid'], mask_scores=z['recomputed_mask_scores'], biel_ids=z['biel_atom_ids'], biel_vals=z['biel_atom_values'], cell_depth=z['cell_depth'], cell_valid=z['cell_valid'],
                 node_tier=z['node_tier'][1], node_dist=z['node_dist'][1], tier=np.asarray(self.d['tier'][r]),
                 rel_depth=np.asarray(self.d['rel_depth'][r]), rel_occl=np.asarray(self.d['rel_occl'][r]), rel_touch=np.asarray(self.d['rel_touch'][r]), pair_attention=np.asarray(self.d['pair_attention'][r]))
        return t


def worker_row(res, derived):
    """graph.build input of a fresh teacher result (TeacherEngine.batch output) and its adapter-derived arrays (modelinput.derive)."""
    lab = np.asarray(res['labels'])[1].astype(np.int64); slot = np.where(lab == 255, -1, lab)
    return dict(al_q=res['al_q'], support33=res['support33'], slot=slot, E=res['E'], U=res['U'], C=res['C'], invalid=res['invalid'], mask_scores=res['recomputed_mask_scores'],
                biel_ids=res['biel_atom_ids'], biel_vals=res['biel_atom_values'], cell_depth=res['cell_depth'], cell_valid=res['cell_valid'], node_tier=np.asarray(res['node_tier'])[1],
                node_dist=np.asarray(res['node_dist'])[1], tier=derived['tier'], rel_depth=derived['rel_depth'], rel_occl=derived['rel_occl'], rel_touch=derived['rel_touch'], pair_attention=derived['pair_attention'])

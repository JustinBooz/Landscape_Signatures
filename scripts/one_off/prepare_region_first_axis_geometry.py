#!/usr/bin/env python3
"""Prepare a UID-attested region-first ViT-L bundle for numerical axes."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
from explanatory_axes import cli as C
SRC = GP / 'outputs_v2_vitl_regionfirst_geometry'
BASE = GP / 'outputs_v2_7b'
OUT = SRC / 'explanatory_axes_20260924'
SPEC = ROOT / 'v2/region_first_axis_geometry_20260924.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def battery():
    original = np.array([1, 3, 4], np.int32)
    selected = np.array([0, 1, 0, 1, 1, 0], bool)
    place = np.array([4, 3, -1, 8, 9, 2], np.int32)
    assert np.array_equal(selected[original], [True, True, True])
    assert np.array_equal(place[original], [3, 8, 9])
    assert np.array_equal(np.flatnonzero(selected[original]), [0, 1, 2])
    assert pa.array(['u1','u3','u4']).equals(pc.take(pa.array(
        ['u0','u1','u2','u3','u4','u5']), pa.array(original)))
    OUT.mkdir(exist_ok=True, parents=True)
    C.atomic_json(OUT / 'adapter_battery.json', dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('region-first axis adapter battery PASS 4')


def main():
    battery_report = json.loads((OUT / 'adapter_battery.json').read_text())
    assert battery_report['complete'] and battery_report['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    audit = json.loads((SRC / 'audit.json').read_text())
    assert audit['ok'] and audit['full_uid_index_rows'] == audit['rows']
    complete = json.loads((SRC / 'complete.json').read_text())
    assert complete['complete'] and complete['rows'] == audit['rows']
    shape_path = SRC / 'embeddings_normed_shape.json'
    shape = json.loads(shape_path.read_text())
    assert shape['complete'] and shape['shape'] == [audit['rows'], 1024]
    marker = SRC / 'V2_ALIGNMENT_ATTESTED.marker'
    assert marker.exists()
    original = np.load(SRC / 'original_row.npy', mmap_mode='r')
    assert len(original) == audit['rows']
    man = pq.read_table(SRC / 'manifest.parquet',
                        columns=['image_uid','original_global_index',
                                 'lv95_easting','lv95_northing'])
    anchor = pq.read_table(BASE / 'manifest.parquet', columns=['image_uid'])
    assert len(man) == len(original) and len(anchor) == complete['original_rows']
    assert np.array_equal(man['original_global_index'].to_numpy(), original)
    assert pc.all(pc.equal(man['image_uid'],
                           pc.take(anchor['image_uid'], pa.array(original)))).as_py()
    selector_path = BASE / 'interrogation/sae_train_selector.npy'
    selector = np.load(selector_path, mmap_mode='r')
    cells_path = ROOT / 'v2/partition/frame_cell.npy'
    place = np.load(cells_path, mmap_mode='r')
    assert len(selector) == len(place) == len(anchor)
    selected = selector[original].astype(bool)
    location = np.column_stack((man['lv95_easting'].to_numpy(),
                                man['lv95_northing'].to_numpy()))
    valid = np.isfinite(location).all(axis=1) & (place[original] >= 0)
    rows = np.flatnonzero(selected & valid)
    source = dict(path=str(SRC / 'embeddings_normed.mmap'),
                  shape=shape['shape'], dtype='float16', format='raw',
                  variant='vitl_regionfirst_v2')
    x = C.open_embeddings(source)
    nonzero = np.ones(len(rows), bool)
    for start in range(0, len(rows), 262144):
        block = np.asarray(x[rows[start:start+262144]], np.float32)
        nonzero[start:start+len(block)] = (
            np.isfinite(block).all(1) & (np.linalg.norm(block, axis=1) > 0))
    excluded_zero = int((~nonzero).sum())
    rows = rows[nonzero]
    uids = np.asarray(man['image_uid'].to_numpy())[rows]
    provenance = dict(variant='vitl_regionfirst_v2',
        manifest=C.identity(SRC / 'manifest.parquet'),
        source_complete=C.identity(SRC / 'complete.json'),
        source_audit=C.identity(SRC / 'audit.json'),
        shape=C.identity(shape_path), alignment=C.identity(marker),
        selector=C.identity(selector_path), partition=C.identity(cells_path),
        original_row=C.identity(SRC / 'original_row.npy'),
        excluded_by_original_selector=int((~selected).sum()),
        invalid_selected_coordinate_or_place=int((selected & ~valid).sum()),
        excluded_zero_vectors_in_view=excluded_zero)
    key = C.digest({'instrument': C.instrument_identity(),
        'source': C.identity(source['path'], False),
        'provenance': provenance, 'weighting': 'scene',
        'adapter': sha(Path(__file__)), 'spec': sha(SPEC)})
    if C.receipt(OUT, 'prepare', key):
        print('region-first axis bundle checkpoint verified')
        return
    C.write_bundle(OUT / 'input', source, rows, uids,
                   location[rows], place[original][rows], 'scene', provenance)
    C.receipt(OUT, 'prepare', key, [OUT / 'input/bundle.json'])
    print('region-first axis bundle prepared', len(rows), flush=True)


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': main}[sys.argv[1]]()

#!/usr/bin/env python
"""Freeze existing axis inputs and a common UID pool; no new scientific measurement."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'graph_pipeline'))
from explanatory_axes import cli as A

SOURCE = REPO / 'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923'
OUT = REPO / 'graph_pipeline/outputs_v2_7b/axis_frame_comparison_20260923'


def main():
    A.certificate()
    A.require_stage(SOURCE, 'snapshot')
    bundle_path = SOURCE / 'input/bundle.json'
    bundle = json.loads(bundle_path.read_text())
    source_path = Path(bundle['source']['path'])
    A.require(A.identity(source_path, False) == bundle['source_identity'],
              'native embedding identity changed')
    snapshot = SOURCE / 'captions.npz'
    metadata = REPO / 'v2_data/caption_campaign/frames.parquet'
    paths = [Path(__file__), REPO / 'v2/axis_frame_comparison_prereg.md',
             snapshot, SOURCE / 'captions.json', bundle_path, metadata,
             SOURCE / 'geometry.npz', SOURCE / 'geometry.json']
    for frame in ('F3', 'FD'):
        root = REPO / 'graph_pipeline/outputs_v2_7b/env_axes' / frame
        paths.extend(root / f for f in ('axes_7b_v2.npy', 'mu_7b_v2.npy',
                                        'discovery_report.json', 'names.json'))
    for k in (16, 32, 64, 128):
        paths.extend([SOURCE / f'axes_k{k}.npz', SOURCE / f'axes_k{k}.json'])
    identities = {str(p): A.identity(p) for p in paths}
    key = A.digest({'inputs': identities, 'native': bundle['source_identity']})
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT / 'prepare.done.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        A.require(receipt['key'] == key, 'input drift: use a new comparison generation')
        for p, identity in receipt['products'].items():
            A.require(A.identity(p) == identity, 'changed comparison preparation product')
        print('Verified existing comparison input pool; no frame scores computed.')
        return
    with np.load(snapshot, allow_pickle=False) as z:
        pos, uids = z['pos'], z['uids']
    arrays = {}
    # Full-content verification of the existing prepared arrays precedes the join.
    for name in ('rows', 'uids', 'folds', 'weights', 'place'):
        ident = bundle['arrays'][name]
        A.require(A.identity(ident['path']) == ident, 'prepared array changed: ' + name)
        arrays[name] = np.load(ident['path'], mmap_mode='r', allow_pickle=False)
    A.require(np.array_equal(arrays['uids'][pos], uids), 'snapshot/prepared UID mismatch')
    A.require(len(set(uids.tolist())) == len(uids), 'duplicate snapshot UID')
    m = pd.read_parquet(metadata, columns=['image_uid', 'source'])
    A.require(m.image_uid.is_unique, 'duplicate metadata UID')
    m = m.set_index('image_uid').reindex(uids)
    A.require(m.source.notna().all(), 'common pool missing source metadata')
    pool = pd.DataFrame({'image_uid': uids, 'selected_position': pos,
                         'native_7b_row': arrays['rows'][pos],
                         'fold': arrays['folds'][pos], 'scene_weight': arrays['weights'][pos],
                         'adaptive_cell': arrays['place'][pos], 'source': m.source.to_numpy()})
    A.require(pool.native_7b_row.is_unique and (pool.scene_weight > 0).all(),
              'invalid common row or weight')
    destination = OUT / 'common_pool.parquet'
    temporary = destination.with_suffix('.parquet.tmp')
    pool.to_parquet(temporary, index=False)
    temporary.replace(destination)
    inventory = {'stage': 'input preparation only; comparison measurement not run',
                 'n_common': len(pool), 'fold_counts': pool.fold.value_counts().sort_index().to_dict(),
                 'source_counts': pool.source.value_counts().to_dict(),
                 'weighting': bundle['weighting'], 'inputs': identities,
                 'native_embedding_identity': bundle['source_identity'],
                 'prepared_array_identities': bundle['arrays'],
                 'scope': 'existing caption-selected subset; retrospective for old F3/FD bases; no new held-out discovery',
                 'unmeasured': ['common frame scores and coverage', 'representative photographic review',
                                'axis-to-atom association and reconstruction', 'capture-disjoint replication']}
    A.atomic_json(OUT / 'input_inventory.json', inventory)
    # Metadata must not have drifted during the read.
    A.require(A.identity(metadata) == identities[str(metadata)], 'source metadata changed during preparation')
    products = {str(p): A.identity(p) for p in (destination, OUT / 'input_inventory.json')}
    A.atomic_json(receipt_path, {'key': key, 'products': products})
    print(json.dumps({'prepared': len(pool), 'fold_counts': inventory['fold_counts'],
                      'out': str(OUT), 'measurement_run': False}))


if __name__ == '__main__':
    main()

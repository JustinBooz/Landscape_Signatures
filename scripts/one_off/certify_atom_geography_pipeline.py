#!/usr/bin/env python
"""Small real-path integration checks for field/pair generation provenance."""
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
import replicate_atom_geography as R


def main():
    original_root = R.ROOT
    checks = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        R.ROOT = root
        for directory in ['metadata', 'pairs', 'fields']:
            (root / directory).mkdir()
        ids = root / 'metadata/cell_ids.npy'
        np.save(ids, np.array([2**60 + 1, 2**60 + 2], np.int64))
        metadata = root / 'metadata/complete.json'
        R.atomic_json(metadata, {'outputs': [R.identity(ids)], 'key': 'synthetic-metadata'})
        field = root / 'fields/DJF.npy'
        np.save(field, np.array([[0, 1, 2], [1, 1, 0], [0, 3, 4], [2, 3, 0]], np.float64))
        group = root / 'fields/DJF.groups.parquet'
        pd.DataFrame({'field_group': np.arange(4)}).to_parquet(group, index=False)
        field_receipt = root / 'fields/DJF.complete.json'
        record = {'outputs': [R.identity(field), R.identity(group)],
                  'metadata_receipt': R.identity(metadata), 'registration': R.identity(R.SPEC)}
        R.atomic_json(field_receipt, record)
        products = []
        for threshold in [1, 2, 3]:
            for band in range(3):
                p = root / 'pairs' / f's0-c{threshold}-b{band}.npz'
                np.savez(p, cell_index=np.array([0, 1], np.int32), center=np.array([0, 1], np.int32),
                         neighbor=np.array([1, 0], np.int32), weight=np.array([.5, .5]), distance_m=np.array([2000., 2000.]))
                products.append(R.identity(p))
        R.atomic_json(root / 'pairs/complete.json', {'outputs': products,
            'script': R.identity(R.__file__), 'registration': R.identity(R.SPEC),
            'key': R.generation_key(R.__file__, R.SPEC, metadata)})
        R.score_fields([0])
        result = pd.read_parquet(root / 'scores/s0-c1-b0.parquet')
        assert np.allclose(result.G, [1, 0, 4])
        assert np.allclose(result.agreement[[0, 2]], [1, 1]) and np.isnan(result.agreement[1])
        checks.append('real scorer path maps two capture halves and preserves constant atoms')
        # Completed output receipt remains in place: provenance must still be
        # checked before accepting a resumed result.
        changed = dict(record)
        changed['metadata_receipt'] = dict(record['metadata_receipt'], sha256='wrong-generation')
        R.atomic_json(field_receipt, changed)
        refused = False
        try:
            R.score_fields([0])
        except AssertionError as exc:
            refused = 'capture metadata differ' in str(exc)
        assert refused
        checks.append('different field and pair metadata refused even when score checkpoints exist')
        changed = dict(record)
        changed['registration'] = dict(record['registration'], sha256='wrong-registration')
        R.atomic_json(field_receipt, changed)
        refused = False
        try:
            R.score_fields([0])
        except AssertionError as exc:
            refused = 'registrations differ' in str(exc)
        assert refused
        checks.append('different field and pair registration refused')
        R.atomic_json(field_receipt, record)
        old_metadata = json.loads(metadata.read_text())
        old_metadata['key'] = 'changed-creator-split'
        R.atomic_json(metadata, old_metadata)
        refused = False
        try:
            R.score_fields([0])
        except AssertionError as exc:
            refused = 'Pair metadata generation drift' in str(exc)
        assert refused
        checks.append('current metadata drift invalidates frozen pair generation')
    R.ROOT = original_root
    R.atomic_json(original_root / 'integration_certificate.json', {
        'status': 'PASS', 'checks': len(checks), 'tests': checks,
        'test_script': R.identity(__file__), 'estimator': R.identity(R.__file__),
        'registration': R.identity(R.SPEC), 'scope': 'Synthetic scorer integration and generation consistency.'})
    print(json.dumps({'status': 'PASS', 'checks': len(checks)}))


if __name__ == '__main__':
    main()

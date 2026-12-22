#!/usr/bin/env python3
"""Evaluate protected head losses with the registered selection comparison.

Read-only scientific inputs; no training, final-test access, promotion, or stage
receipt. Accepts existing full-SHA protection receipts, never loose fit files.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'graph_pipeline'))
from explanatory_axes.multilevel import config as C, geographic as G
from explanatory_axes.multilevel.store import Store, atomic_json, sha, same_identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipts', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from explanatory_axes.multilevel.certification import load_certifications
    load_certifications()
    store = Store(C.generation('mlaxes_20261002'))
    manifests = list((store.out / 'trials/_geographic_cache').glob('*/manifest.json'))
    rows = []
    for receipt_path in args.receipts:
        receipt = json.loads(receipt_path.read_text())
        assert receipt['state'] == 'full_sha_verified'
        folder = Path(receipt['local_root'])
        for name in ('result.json', 'G.npy'):
            assert sha(folder / name) == receipt['files'][name]['sha256'], f'Protected file changed: {name}'
        result = json.loads((folder / 'result.json').read_text())
        assert result['solver_converged']
        identity = result['identity']['selection']
        matches = [(m, json.loads(m.read_text())) for m in manifests]
        matches = [(m, d) for m, d in matches if d['identity'] == identity]
        assert len(matches) == 1, 'Exact selection-cache identity required'
        manifest, data = matches[0]
        fields = ('weight', 'delta', 'coords', 'd1', 'capture')
        for name in fields:
            assert same_identity(data['files'][name]), f'Selection cache changed: {name}'
        arrays = {name: np.load(data['files'][name]['path'], mmap_mode='r') for name in fields}
        loss = np.load(folder / 'G.npy', mmap_mode='r')
        assert loss.shape == arrays['d1'].shape
        assert np.isfinite(loss[np.asarray(arrays['delta'], dtype=bool)]).all()
        comparisons = G.Comparisons(store, SimpleNamespace(a=arrays))
        comparison = comparisons.compare(loss, arrays['d1'])
        rows.append(dict(result=str(folder / 'result.json'), receipt=str(receipt_path),
            receipt_sha256=sha(receipt_path), selection_manifest=str(manifest),
            lengths=[f['length'] for f in result['identity']['features']],
            ranks=result['ranks'], ridge=result['lambda_f'],
            comparison_against_cell_mean=comparison))
        atomic_json(args.output, dict(status='partial selection evidence; no nomination or final confirmation',
            generated_unix=time.time(), evaluator_sha256=sha(Path(__file__)), rows=rows,
            all_ten_2048_ridges_required=True, final_test_accessed=False, stage_receipt_written=False))
        print(json.dumps(dict(ridge=result['lambda_f'], delta=comparison['primary']['delta'],
                              scope=comparison['inference_scope'])), flush=True)


if __name__ == '__main__':
    main()

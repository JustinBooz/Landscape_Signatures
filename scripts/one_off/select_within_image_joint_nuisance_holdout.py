#!/usr/bin/env python3
"""Freeze a new disjoint, source-blind joint-score challenge."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import select_within_image_atom_validation as V

OUT = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
SPEC = ROOT / 'v2/within_image_joint_nuisance_holdout_20260925.md'
PREVIOUS = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation/selected.parquet'


def main(command):
    assert command in ('battery', 'select', 'render')
    V.OUT = OUT
    V.SPEC = SPEC
    V.SALT = V.np.uint64(int.from_bytes(hashlib.sha256(
        b'within-image-joint-nuisance-holdout-20260925-v1').digest()[:8], 'little'))
    V.EXTRA = [*V.EXTRA, PREVIOUS]
    assert PREVIOUS.exists()
    getattr(V, command)()
    if command == 'select':
        selection = json.loads((OUT / 'selection_complete.json').read_text())
        assert selection['complete'] and selection['photos'] == 96
        receipt = dict(complete=True, purpose='Prospective joint-score challenge',
            salt_hex=f'{int(V.SALT):016x}', previous_sha256=V.sha(PREVIOUS),
            specification_sha256=V.sha(SPEC), wrapper_sha256=V.sha(Path(__file__)),
            selector_sha256=V.sha(Path(V.__file__)),
            selection_sha256=V.sha(OUT / 'selected.parquet'))
        (OUT / 'wrapper_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    assert len(sys.argv) == 2
    main(sys.argv[1])

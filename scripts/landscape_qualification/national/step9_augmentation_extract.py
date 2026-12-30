#!/usr/bin/env python3
"""Extract only the registered missing 67.5-degree ring, retaining old data."""
from pathlib import Path
import argparse
import hashlib
import json
import step9_crop_phase as base

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_augmentation_20261230')

def configure():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    if protocol['new_phase_degrees'] != [67.5] or protocol['new_views'] != 384:
        raise ValueError('Registered augmentation scope differs')
    base.PHASES = (67.5,)
    base.OUT = ROOT / 'run'
    base.IMPLEMENTATION = ROOT / 'implementation'
    # Retain the original source-manifest/protocol validation and frozen runtime.
    # Only the output destination and admitted physical render phase change.
    base.ray_grid.cache_clear()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=('prepare','run'))
    p.add_argument('--card', type=int, default=1)
    args = p.parse_args()
    configure()
    if args.operation == 'prepare':
        base.prepare()
    else:
        base.run(args.card)
    receipt = base.OUT / ('input_index.json' if args.operation == 'prepare' else 'run_receipt.json')
    result = json.loads(receipt.read_text())
    if result.get('face_inputs') != 384:
        raise ValueError('Augmentation face count differs')
    result['augmentation_protocol_sha256'] = hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    result['source_sha256'] = {
        str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__),Path(base.__file__))}
    base.atomic_json(receipt,result)

if __name__ == '__main__':
    main()

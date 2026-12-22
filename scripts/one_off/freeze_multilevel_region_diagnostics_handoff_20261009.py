#!/usr/bin/env python3
"""Freeze verified diagnostics separately from the immutable primary delivery."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import build_multilevel_region_handoff_20261009 as H


def job_id(item):
    return f"{item['scope']}/{item['family']}_{item['level']:05d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=H.DEFAULT)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    primary_path = root / 'PRIMARY_COMPLETE_WEBSITE_HANDOFF.json'
    previous_path = args.previous or primary_path
    primary = json.loads(primary_path.read_text())
    previous = json.loads(previous_path.read_text())
    assert primary['primary_delivery_complete']
    assert previous['model'] == primary['model']
    previous_levels = previous.get('verified_primary_levels', previous.get('verified_diagnostic_levels', []))
    seen = {job_id(x) for x in previous_levels if x.get('diagnostics_verification')}
    levels = []
    for item in primary['verified_primary_levels']:
        directory = Path(item['directory'])
        main = json.loads((directory / 'PRIMARY.json').read_text())
        checked = H.verified_diagnostics(directory, main)
        if checked is None:
            continue
        assert H.sha(Path(item['verification'])) == item['verification_sha256']
        assert H.sha(Path(item['package'])) == item['package_sha256']
        path = directory / 'DIAGNOSTICS.json'
        receipt = json.loads(path.read_text())
        assert receipt['binding'] == main['binding']
        levels.append(dict(
            scope=item['scope'], family=item['family'], level=item['level'],
            directory=str(directory), cell_m=item['cell_m'], cells=item['cells'],
            primary_verification=item['verification'],
            primary_verification_sha256=item['verification_sha256'],
            diagnostics_status='independently_verified_with_qualifications',
            diagnostics_receipt=str(path), diagnostics_receipt_sha256=H.sha(path),
            diagnostics_verification=str(directory / 'DIAGNOSTICS_VERIFIED.json'),
            diagnostics_verification_sha256=H.sha(directory / 'DIAGNOSTICS_VERIFIED.json'),
            diagnostic_binding=receipt['diagnostic_binding'],
            tested_cuts=receipt['K'], variant_summary=receipt['variants'],
            split_half_raw_coordinate_correlation=receipt['split_half_raw_coordinate_correlation'],
            output_files=receipt['outputs'], qualifications=checked['qualifications'],
        ))
    assert seen.issubset({job_id(x) for x in levels}), 'A previously delivered diagnostic is no longer verified'
    # Recheck immutable fingerprints after collecting every level.
    for item in levels:
        directory = Path(item['directory'])
        assert H.verified_diagnostics(directory, json.loads((directory / 'PRIMARY.json').read_text()))
    new = [job_id(x) for x in levels if job_id(x) not in seen]
    if not new:
        print(json.dumps({'status': 'no_new_verified_diagnostics', 'verified_count': len(levels)}))
        return
    now = datetime.now(timezone.utc)
    dest = root / 'diagnostic_handoffs' / f"DIAGNOSTIC_HANDOFF_{now:%Y%m%dT%H%M%SZ}.json"
    dest.parent.mkdir(exist_ok=True)
    data = dict(
        schema='multilevel-diagnostic-handoff-v1', created_utc=now.isoformat(),
        model=primary['model'], primary_snapshot=str(primary_path), primary_snapshot_sha256=H.sha(primary_path),
        previous_handoff=str(previous_path), previous_handoff_sha256=H.sha(previous_path),
        newly_verified_jobs=new, verified_diagnostic_count=len(levels),
        pending_available_primary_count=len(primary['verified_primary_levels']) - len(levels),
        verified_diagnostic_levels=levels,
        qualification='Cumulative diagnostic evidence only at each listed tested cut; does not replace primary maps or establish boundary accuracy. Numerical verification is not a passing threshold for stability or landscape meaning.',
    )
    with dest.open('x') as handle:
        handle.write(json.dumps(data, indent=2, allow_nan=False) + '\n')
    saved = json.loads(dest.read_text())
    assert saved == data
    print(json.dumps({'handoff': str(dest), 'sha256': H.sha(dest), 'newly_verified_jobs': new,
                      'verified_diagnostic_count': len(levels)}))


if __name__ == '__main__':
    main()

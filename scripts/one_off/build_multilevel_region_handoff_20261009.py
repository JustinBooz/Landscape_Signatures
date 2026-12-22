#!/usr/bin/env python3
"""Publish a bounded inventory of independently verified region deliveries.

This records primary-map readiness. Robustness receipts remain separate and are
never silently promoted to independent diagnostic certification.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import time

DEFAULT = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fingerprint_is_current(snapshot):
    if not snapshot:
        return False
    for name, expected in snapshot.items():
        try:
            stat = Path(name).stat()
        except FileNotFoundError:
            return False
        actual = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                      ctime_ns=stat.st_ctime_ns, device=stat.st_dev, inode=stat.st_ino)
        if actual != expected:
            return False
    return True


def verified_diagnostics(level, primary):
    path = level / 'DIAGNOSTICS_VERIFIED.json'
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if not (receipt.get('complete') and receipt.get('direct_checks')
            and receipt.get('status') == 'verified_retained_diagnostics'
            and receipt.get('binding') == primary['binding']):
        return None
    snapshot = receipt.get('resume_fingerprint', {})
    if not snapshot or str(level / 'DIAGNOSTICS.json') not in snapshot:
        return None
    if not fingerprint_is_current(snapshot):
        return None
    return receipt


def resolution_status(out, model):
    root = out / 'resolution_comparison'
    path = root / 'RESOLUTION_COMPARISON_VERIFIED.json'
    result = dict(status='pending', calculated_bandwidths=len(list(root.glob('gaussian_*/COMPARISON.json'))),
                  verification=None, verification_sha256=None,
                  qualification='Paired lattice-resolution sensitivity is separate from bootstrap/source stability and boundary accuracy.')
    if result['calculated_bandwidths']:
        result['status'] = 'calculated_pending_independent_verification'
    if path.exists():
        receipt = json.loads(path.read_text())
        expected = {1, 2, 3, 5, 7, 10, 15, 20, 30, 50}
        if (receipt.get('complete') and receipt.get('model') == model
                and {x['bandwidth_km'] for x in receipt.get('verified', [])} == expected
                and fingerprint_is_current(receipt.get('resume_fingerprint'))):
            result.update(status='independently_verified_with_qualifications', verification=str(path),
                          verification_sha256=sha(path), qualification=receipt['qualification'])
    return result


def build(out):
    ready = json.loads((out / 'READY.json').read_text())
    ready_hash = sha(out / 'READY.json')
    levels = []
    for path in sorted((out / 'regions').glob('*/*/DELIVERY_VERIFIED.json')):
        level = path.parent
        verification = json.loads(path.read_text())
        primary_path, package_path = level / 'PRIMARY.json', level / 'public/PACKAGE.json'
        if not verification.get('complete'):
            continue
        for key, actual in [('PRIMARY.json', sha(primary_path)),
                            ('PACKAGE.json', sha(package_path)), ('READY.json', ready_hash)]:
            if verification['inputs'][key] != actual:
                raise ValueError(f'Stale delivery verification: {path}: {key}')
        primary = json.loads(primary_path.read_text())
        package = json.loads(package_path.read_text())
        geometry = json.loads((level / 'geometry.json').read_text())
        if not (primary['model'] == package['model'] == verification['model'] == ready['model']):
            raise ValueError(f'Model identity mismatch: {path}')
        diagnostics = level / 'DIAGNOSTICS.json'
        diagnostic_verification = verified_diagnostics(level, primary)
        levels.append(dict(
            **primary['job'], directory=str(level), cells=primary['cells'],
            cut_min=min(primary['K']), cut_max=max(primary['K']), cuts=len(primary['K']),
            cell_m=geometry['cell_m'], primary_status='independently_verified',
            verification=str(path), verification_sha256=sha(path),
            primary=str(primary_path), package=str(package_path),
            package_sha256=sha(package_path), geometry=str(level / 'geometry.json'),
            labels=str(level / 'public/labels.bin.gz'),
            full_tree=str(level / 'primary.npz'), palettes=str(level / 'public/palettes.json'),
            support=str(level / 'public/support.npz'),
            diagnostics_status=('independently_verified_with_qualifications' if diagnostic_verification
                                else 'receipt_present_not_independently_certified' if diagnostics.exists() else 'pending'),
            diagnostics_receipt=str(diagnostics) if diagnostics.exists() else None,
            diagnostics_verification=str(level / 'DIAGNOSTICS_VERIFIED.json') if diagnostic_verification else None,
            diagnostics_verification_sha256=sha(level / 'DIAGNOSTICS_VERIFIED.json') if diagnostic_verification else None,
            diagnostics_qualifications=diagnostic_verification['qualifications'] if diagnostic_verification else [],
        ))
    campaign = json.loads((out / 'campaign.json').read_text())
    unavailable = []
    for path in sorted((out / 'regions').glob('*/*/UNAVAILABLE.json')):
        item = json.loads(path.read_text())
        if item['binding']['model'] != ready['model'] or item['binding']['inputs']['READY.json'] != ready_hash:
            raise ValueError(f'Stale unavailable receipt: {path}')
        checked = path.with_name('UNAVAILABLE_VERIFIED.json')
        independent = json.loads(checked.read_text()) if checked.exists() else {}
        independently_verified = (independent.get('complete')
                                  and independent.get('binding') == item['binding']
                                  and independent.get('inputs', {}).get(str(path)) == sha(path))
        unavailable.append(dict(**item['job'], reason=item['reason'], receipt=str(path),
                                receipt_sha256=sha(path),
                                independent_verification=str(checked) if independently_verified else None,
                                verification_sha256=sha(checked) if independently_verified else None))
    counts = {phase: dict(Counter(value['status'] for value in jobs.values()))
              for phase, jobs in campaign.get('phases', {}).items()}
    audit = out / 'GAUSSIAN_SUPPORT_CONVENTION.json'
    completion_path = out / 'PRIMARY_DELIVERY_VERIFICATION_COMPLETE.json'
    completion = json.loads(completion_path.read_text()) if completion_path.exists() else {}
    def job_id(item):
        return f"{item['scope']}/{item['family']}_{item['level']:05d}"
    primary_complete = bool(
        completion.get('complete') and completion.get('model') == ready['model']
        and completion.get('input_ready_sha256') == ready_hash
        and completion.get('expected_primary_jobs') == 401
        and len(levels) + len(unavailable) == 401
        and all(x['independent_verification'] for x in unavailable)
        and {(job_id(x), x['verification_sha256']) for x in levels}
            == {(x['job'], x['verification_sha256']) for x in completion.get('verified', [])}
        and {(job_id(x), x['verification_sha256']) for x in unavailable}
            == {(x['job'], x['verification_sha256']) for x in completion.get('unavailable', [])})
    diagnostic_count = sum(x['diagnostics_verification'] is not None for x in levels)
    resolution = resolution_status(out, ready['model'])
    complete = (primary_complete and diagnostic_count == len(levels)
                and resolution['status'] == 'independently_verified_with_qualifications')
    data = dict(
        schema='multilevel-region-handoff-v1', generated_at_unix=time.time(),
        model=ready['model'], staged_input_sha256=ready_hash,
        delivery_status=('complete_with_qualifications' if complete else
                         'primary_complete_diagnostics_pending' if primary_complete else
                         'partial_primary_delivery'), expected_primary_jobs=401,
        primary_delivery_complete=primary_complete,
        primary_completion_verification=str(completion_path) if primary_complete else None,
        primary_completion_verification_sha256=sha(completion_path) if primary_complete else None,
        verified_primary_count=len(levels), verified_primary_levels=levels,
        verified_diagnostic_count=diagnostic_count,
        verified_unavailable_primary_count=sum(x['independent_verification'] is not None for x in unavailable),
        unavailable_primary_levels=unavailable,
        campaign_status_snapshot=counts, campaign_receipt=str(out / 'campaign.json'),
        colour_frame=str(out / 'colour_frame/FROZEN.json'),
        gaussian_support_qualification=str(audit) if audit.exists() else None,
        resolution_comparison=resolution,
        qualifications=[
            'All partitions use all 2112 raw unwhitened current-model axes; colour uses a lossy shared three-coordinate Oklab frame.',
            'Recorded captures are the support denominator, not constituent image views.',
            'Gaussian support preserves the earlier denominator times 2*pi*sigma_cells^2 convention; this approximates finite-kernel unit-peak normalization. Consult the support audit.',
            'Bootstrap, source, split-half, standardized-coordinate and lattice-resolution diagnostics must be qualified separately from primary-map readiness.',
            'Diagnostic agreement is maximum-overlap membership retention, not Jaccard matching or boundary stability.',
            'Missing cells in any weighted variant, including national bootstraps, may use primary field values to retain topology; those cells receive zero agreement but can influence neighbouring partitions.',
            'Split-half raw-coordinate profiles use each half\'s own available cells inside the fixed primary windows; their contributing cell sets need not be identical.',
            'National arrays use 500 m cells; city cores use 50 m cells. Finer cells do not imply equally fine effective information.',
            'Numeric cell IDs are south-up. Styled images are north-up, borderless and transparent outside supported cells.',
            'National component bridges are explicit in each geometry receipt; they are not observed landscape boundaries.',
            'Unavailable city/support combinations must stay unavailable; never substitute an older generation.',
        ],
    )
    write(out / 'REGION_HANDOFF.json', data)
    print(json.dumps(dict(verified_primary_count=len(levels), campaign_status=counts,
                          handoff=str(out / 'REGION_HANDOFF.json'))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.out.resolve()
    with (out / '.region_handoff.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        build(out)


if __name__ == '__main__':
    main()

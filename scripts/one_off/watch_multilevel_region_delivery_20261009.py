#!/usr/bin/env python3
"""Bounded, restartable primary-delivery verification and handoff inventory.

Run behind the memory gate with 8 GiB and two CPU cores. This watcher never
certifies diagnostic results or sends messages to another thread. Completed
verification is reused only through the verifier's bound-file fingerprint rule.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage

import run_multilevel_regions_20261009 as R
import verify_multilevel_region_delivery_20261009 as V

EXPECTED_JOBS = 401
DEFAULT_PREDECESSOR = 'multilevel-national-delivery-check-20261009'


def priority(job):
    return (0 if job['scope'] == 'national' else 1 if job['level'] == 30 else 2,
            job['scope'], job['family'], job['level'])


def verify_reusing_unchanged_receipt(level, out):
    """Reuse the verifier's fingerprint without changing an immutable receipt SHA."""
    path = level / 'DELIVERY_VERIFIED.json'
    if path.exists():
        previous = json.loads(path.read_text())
        snapshot = previous.get('resume_fingerprint')
        if (previous.get('schema') == V.SCHEMA and previous.get('complete') is True
                and previous.get('model') == R.MODEL and snapshot
                and previous.get('verification_code_sha256') == V.sha(V.__file__)
                and V.fingerprint(snapshot) == snapshot
                and previous.get('diagnostics_at_verification') == V.diagnostics_status(level, previous['binding'])):
            return previous
    return V.verify(level, out)


def wait_for_predecessor(unit, out):
    announced = False
    while True:
        query = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'ExecMainStatus', '-p', 'LoadState'],
                               capture_output=True, text=True)
        state = dict(line.split('=', 1) for line in query.stdout.splitlines() if '=' in line)
        if state.get('ActiveState') not in ('active', 'activating', 'deactivating'):
            if query.returncode != 0 or state.get('LoadState') == 'not-found' or state.get('ExecMainStatus') != '0' or state.get('ActiveState') == 'failed':
                national = [job for job in R.jobs() if job['scope'] == 'national']
                if len(national) != 16 or not all((R.jobdir(job) / 'DELIVERY_VERIFIED.json').exists() for job in national):
                    raise RuntimeError(f'Predecessor unavailable/unsuccessful and the full national verified ladder is absent: {unit}: {state}')
                # Successful transient systemd units may disappear. The actual
                # sixteen bound verification receipts are the completion proof.
                for job in national:
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = verify_reusing_unchanged_receipt(R.jobdir(job), out)
                    if result is None:
                        raise RuntimeError('A national verification became unavailable')
                print(json.dumps({'stage': 'predecessor-receipts-confirmed', 'levels': 16, 'unit': unit}), flush=True)
            return
        if not announced:
            print(json.dumps({'stage': 'watcher-waiting', 'unit': unit}), flush=True)
            announced = True
        time.sleep(20)


def build_inventory(out):
    subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('build_multilevel_region_handoff_20261009.py')),
                    '--out', str(out)], cwd=R.ROOT, check=True)


def unavailable_support_check(count_grid, pad, radius, minimum):
    """Exact integer box support and independent 8-neighbour labelling."""
    height, width = count_grid.shape
    table = np.zeros((height + 1, width + 1), np.int64)
    table[1:, 1:] = np.cumsum(np.cumsum(count_grid, axis=0, dtype=np.int64), axis=1, dtype=np.int64)
    rows, cols = np.arange(height), np.arange(width)
    y0, y1 = np.maximum(rows - radius, 0), np.minimum(rows + radius + 1, height)
    x0, x1 = np.maximum(cols - radius, 0), np.minimum(cols + radius + 1, width)
    mass = (table[y1[:, None], x1[None, :]] - table[y0[:, None], x1[None, :]]
            - table[y1[:, None], x0[None, :]] + table[y0[:, None], x0[None, :]])
    eligible = mass >= minimum
    core = np.zeros((height, width), bool)
    core[pad:height - pad, pad:width - pad] = True
    eligible &= core
    labels, components = ndimage.label(eligible, structure=np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    return int(eligible.sum()), int(components), sizes


def verify_unavailable(job, out):
    level = R.jobdir(job)
    path = level / 'UNAVAILABLE.json'
    report = json.loads(path.read_text())
    bound = R.binding(job)
    if report.get('binding') != bound or not report.get('reason'):
        raise ValueError(f'Unbound or unexplained unavailable receipt: {path}')
    scope = out / 'scopes' / job['scope']
    geom_path, group_path = scope / 'geometry.json', scope / 'groups.npz'
    inputs = {str(p): V.sha(p) for p in [path, geom_path, group_path, out / 'READY.json', Path(__file__).resolve()]}
    receipt_path = level / 'UNAVAILABLE_VERIFIED.json'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous.get('complete') is True and previous.get('inputs') == inputs and previous.get('binding') == bound:
            return previous
    if job['scope'] == 'national' or job['family'] != 'adaptive':
        raise ValueError('Independent unavailable checker currently requires a city adaptive-support job')
    ready = json.loads((out / 'READY.json').read_text())
    for source_path in [geom_path, group_path]:
        record = next(item for item in ready['files'] if item['path'] == str(source_path.relative_to(out)))
        if inputs[str(source_path)] != record['sha256'] or source_path.stat().st_size != record['bytes']:
            raise ValueError('Unavailable job input differs from verified staging')
    geometry = json.loads(geom_path.read_text())
    if geometry['model'] != R.MODEL or geometry['cell_m'] != 50:
        raise ValueError('Unexpected city model or lattice for independent support check')
    with np.load(group_path, allow_pickle=False) as groups:
        counts = np.bincount(groups['cell_ids'], weights=groups['count'], minlength=geometry['H'] * geometry['W'])
    if not np.array_equal(counts, counts.astype(np.int64)) or int(counts.sum()) != geometry['capture_count']:
        raise ValueError('City group counts are not a conserved integer capture population')
    # On the adopted 50 m ladder radius64 is the largest allowed window.
    # Counts are nonnegative, so its support exactly characterizes whether any
    # candidate radius can satisfy the threshold; no scene scores are needed.
    pad, radius = int(7000 / geometry['cell_m']), 64
    supported, components, sizes = unavailable_support_check(counts.astype(np.int64).reshape(geometry['H'], geometry['W']),
                                                              pad, radius, job['level'])
    reason = report['reason']
    if 'insufficient supported cells' in reason.lower():
        if supported >= 3 or report.get('cells') != supported:
            raise ValueError('Independent support does not reproduce insufficient-cell status')
        reason_kind = 'fewer than three supported core cells'
    else:
        match = re.search(r'has\s+(\d+)\s+disconnected\s+components', reason, re.I)
        if match is None or components <= 1 or components != int(match.group(1)):
            raise ValueError(f'Independent support does not reproduce disconnected status: {reason}; measured {components}')
        reason_kind = 'disconnected supported analytical core'
    receipt = {'schema': 'multilevel-unavailable-verification-v1', 'complete': True,
               'model': R.MODEL, 'job': job, 'binding': bound, 'inputs': inputs,
               'verified_at_unix': time.time(), 'reason_kind': reason_kind,
               'reason': reason, 'supported_core_cells': supported, 'components': components,
               'component_sizes': sizes.tolist(), 'minimum_recorded_captures': job['level'],
               'maximum_radius_cells': radius, 'cell_m': geometry['cell_m'], 'core_width_m': 15000,
               'method': 'Exact int64 summed-area box counts from staged cell/source/global-block groups; independent scipy.ndimage.label with eight-neighbour connectivity inside the centered 15 km analytical core.',
               'qualification': 'This verifies why the adopted support/connectivity rule cannot produce a primary map; it does not establish an absence of landscape structure.'}
    V.savej(receipt_path, receipt)
    print(json.dumps({'stage': 'unavailable-independently-verified', 'job': job,
                      'supported_cells': supported, 'components': components}), flush=True)
    return receipt


def run(out, predecessor, once=False):
    out = Path(out).resolve()
    if out != R.OUT.resolve():
        raise ValueError('REGION_OUTPUT and --out must name the same campaign generation')
    ready = json.loads((out / 'READY.json').read_text())
    if ready['model'] != R.MODEL:
        raise ValueError('Current input/model identity differs')
    ready_sha = V.sha(out / 'READY.json')
    jobs = sorted(R.jobs(), key=priority)
    if len(jobs) != EXPECTED_JOBS:
        raise ValueError(f'Expected {EXPECTED_JOBS} registered primary jobs, got {len(jobs)}')
    keys = [f"{j['scope']}/{j['family']}_{j['level']:05d}" for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate primary job in campaign schedule')
    status = {'schema': 'multilevel-primary-delivery-watch-v1', 'model': R.MODEL,
              'input_ready_sha256': ready_sha, 'expected_primary_jobs': EXPECTED_JOBS,
              'watcher_code_sha256': V.sha(__file__), 'started_unix': time.time(),
              'diagnostic_certification': 'not provided by this watcher', 'status': 'running'}
    status_path = out / 'PRIMARY_DELIVERY_WATCH.json'
    V.savej(status_path, status)
    inventory_refreshed = False
    try:
        if predecessor:
            wait_for_predecessor(predecessor, out)
        while True:
            if V.sha(out / 'READY.json') != ready_sha:
                raise ValueError('Input staging generation changed while watching')
            verified, unavailable, pending, new_count, new_unavailable = [], [], [], 0, 0
            batch = 0
            for job_index, (key, job) in enumerate(zip(keys, jobs)):
                level = R.jobdir(job)
                status['current_job'] = key
                unavailable_path = level / 'UNAVAILABLE.json'
                if unavailable_path.exists():
                    uv_path = level / 'UNAVAILABLE_VERIFIED.json'
                    before_unavailable = json.loads(uv_path.read_text()) if uv_path.exists() else {}
                    absent = verify_unavailable(job, out)
                    unavailable.append({'job': key, 'reason': absent['reason'], 'path': str(unavailable_path),
                                        'sha256': V.sha(unavailable_path),
                                        'independent_verification': str(level / 'UNAVAILABLE_VERIFIED.json'),
                                        'verification_sha256': V.sha(level / 'UNAVAILABLE_VERIFIED.json')})
                    if absent['verified_at_unix'] != before_unavailable.get('verified_at_unix'):
                        new_unavailable += 1
                        batch += 1
                    if batch >= 5:
                        build_inventory(out)
                        inventory_refreshed = True
                        batch = 0
                        status.update(updated_unix=time.time(), verified_primary_count=len(verified),
                                      unavailable_primary_count=len(unavailable), scan_visited=job_index + 1,
                                      pending_primary_count=len(pending) + len(jobs) - job_index - 1,
                                      newly_verified_this_pass=new_count, newly_unavailable_verified_this_pass=new_unavailable,
                                      scan_complete=False, pending=pending, unavailable=unavailable, verified=verified)
                        V.savej(status_path, status)
                    continue
                if not (level / 'PRIMARY.json').exists() or not (level / 'public/PACKAGE.json').exists():
                    pending.append(key)
                    continue
                verified_path = level / 'DELIVERY_VERIFIED.json'
                before = json.loads(verified_path.read_text()) if verified_path.exists() else {}
                messages = io.StringIO()
                with contextlib.redirect_stdout(messages):
                    result = verify_reusing_unchanged_receipt(level, out)
                if result is None:
                    pending.append(key)
                    continue
                verified.append({'job': key, 'verification': str(verified_path),
                                 'verification_sha256': V.sha(verified_path),
                                 'diagnostics': result['diagnostics_at_verification']['status']})
                if result['verified_at_unix'] != before.get('verified_at_unix'):
                    print(messages.getvalue(), end='', flush=True)
                    new_count += 1
                    batch += 1
                elif result.get('diagnostics_at_verification') != before.get('diagnostics_at_verification'):
                    batch += 1
                if batch >= 5:
                    build_inventory(out)
                    inventory_refreshed = True
                    batch = 0
                    status.update(updated_unix=time.time(), verified_primary_count=len(verified),
                                  unavailable_primary_count=len(unavailable), scan_visited=job_index + 1,
                                  pending_primary_count=len(pending) + len(jobs) - job_index - 1,
                                  newly_verified_this_pass=new_count, newly_unavailable_verified_this_pass=new_unavailable,
                                  scan_complete=False, pending=pending, unavailable=unavailable, verified=verified)
                    V.savej(status_path, status)
            if batch or not inventory_refreshed:
                build_inventory(out)
                inventory_refreshed = True
            status.update(updated_unix=time.time(), verified_primary_count=len(verified),
                          unavailable_primary_count=len(unavailable), pending_primary_count=len(pending),
                          newly_verified_this_pass=new_count, newly_unavailable_verified_this_pass=new_unavailable,
                          scan_complete=True, scan_visited=len(jobs), pending=pending, unavailable=unavailable,
                          verified=verified, current_job=None)
            V.savej(status_path, status)
            print(json.dumps({'stage': 'primary-delivery-watch-pass', 'verified': len(verified),
                              'unavailable': len(unavailable), 'pending': len(pending), 'newly_verified': new_count}), flush=True)
            if not pending and len(verified) + len(unavailable) == EXPECTED_JOBS:
                completion = dict(status, status='complete', complete=True, completed_unix=time.time(),
                                  definition='All registered primary jobs have complete numerical/maps verification or an explicitly bound unavailable receipt.',
                                  qualification='Bootstrap, source, split-half, coordinate and lattice-resolution diagnostics remain separately qualified.',
                                  handoff=str(out / 'REGION_HANDOFF.json'),
                                  gaussian_support_qualification=str(out / 'GAUSSIAN_SUPPORT_CONVENTION.json'),
                                  colour_frame=str(out / 'colour_frame/FROZEN.json'))
                V.savej(out / 'PRIMARY_DELIVERY_VERIFICATION_COMPLETE.json', completion)
                V.savej(status_path, completion)
                build_inventory(out)
                return completion
            if once:
                return status
            if new_count + new_unavailable == 0:
                time.sleep(60)
    except BaseException as error:
        status.update(status='failed', failed_unix=time.time(), error=f'{type(error).__name__}: {error}')
        V.savej(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=R.OUT)
    parser.add_argument('--wait-for-unit', default=DEFAULT_PREDECESSOR)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    run(args.out, args.wait_for_unit, args.once)


if __name__ == '__main__':
    main()

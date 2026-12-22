#!/usr/bin/env python3
"""Bounded, restartable independent verification of completed regional diagnostics.

Run through _gated_run.sh with 8 GiB and two CPU cores. Production jobs and
primary-delivery verification remain separate. Only retained-v2 diagnostics
are eligible, and completion accounts for the full registered primary ladder,
including unavailable levels independently proven by the primary watcher.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import run_multilevel_regions_20261009 as R
import verify_multilevel_region_diagnostics_20261009 as V

EXPECTED_JOBS = 401
SCHEMA = 'multilevel-diagnostic-delivery-watch-v1'
METHOD = 'retained-variant-trees-v2'


def priority(job):
    return (0 if job['scope'] == 'national' else 1 if job['level'] == 30 else 2,
            job['scope'], job['family'], job['level'])


def key_for(job):
    return f"{job['scope']}/{job['family']}_{job['level']:05d}"


def current_verified(level):
    """The diagnostic verifier's stat fingerprint is its immutable resume gate."""
    path = level / 'DIAGNOSTICS_VERIFIED.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    snapshot = result.get('resume_fingerprint', {})
    required = {str(level / name) for name in ['DIAGNOSTICS.json', 'PRIMARY.json',
                                               'primary.npz', 'field.npy']}
    required.add(str(Path(V.__file__).resolve()))
    if not (result.get('schema') == V.SCHEMA and result.get('complete') is True
            and result.get('status') == 'verified_retained_diagnostics'
            and result.get('direct_checks') is True and result.get('model') == R.MODEL
            and required <= set(snapshot)):
        return None
    try:
        if V.fingerprint(snapshot) != snapshot:
            return None
    except FileNotFoundError:
        return None
    return result


class HashCache:
    """Avoid rereading shared frozen inputs when many unavailable levels use them."""
    def __init__(self):
        self.values = {}

    def digest(self, path):
        path = str(Path(path).resolve())
        snapshot = V.fingerprint([path])[path]
        old = self.values.get(path)
        if old and old[0] == snapshot:
            return old[1]
        digest = V.sha(path)
        V.require(V.fingerprint([path])[path] == snapshot, f'Input changed while hashing: {path}')
        self.values[path] = (snapshot, digest)
        return digest


def verified_unavailable(level, job, out, ready_sha, hashes):
    """Consume an existing independent proof; never recompute or create one."""
    proof_path = level / 'UNAVAILABLE_VERIFIED.json'
    if not proof_path.exists():
        return None
    proof = json.loads(proof_path.read_text())
    unavailable_path = level / 'UNAVAILABLE.json'
    report = json.loads(unavailable_path.read_text())
    base = proof.get('binding', {})
    V.require(proof.get('schema') == 'multilevel-unavailable-verification-v1'
              and proof.get('complete') is True and proof.get('model') == R.MODEL
              and proof.get('job') == job and base.get('job') == job
              and base.get('model') == R.MODEL and report.get('binding') == base,
              f'Unavailable proof has wrong identity: {proof_path}')
    V.require(job['scope'] != 'national' and job['family'] == 'adaptive',
              'Unavailable proof is outside the independently checked city support method')
    required = {str(out / 'READY.json'), str(unavailable_path),
                str(out / 'scopes' / job['scope'] / 'geometry.json'),
                str(out / 'scopes' / job['scope'] / 'groups.npz'),
                str(Path(__file__).with_name('watch_multilevel_region_delivery_20261009.py').resolve())}
    inputs = proof.get('inputs', {})
    V.require(required <= set(inputs) and inputs[str(out / 'READY.json')] == ready_sha,
              f'Unavailable proof lacks bound input provenance: {proof_path}')
    for name, digest in inputs.items():
        V.require(hashes.digest(name) == digest, f'Unavailable proof input changed: {name}')
    required_binding = {'READY.json', f"scopes/{job['scope']}/geometry.json",
                        f"scopes/{job['scope']}/groups.npz",
                        'run_multilevel_regions_20261009.py', 'multilevel_region_engine_20261009.py'}
    V.require(required_binding <= set(base.get('inputs', {})), 'Unavailable binding is incomplete')
    for name, digest in base['inputs'].items():
        path = out / name if '/' in name or name == 'READY.json' else R.ROOT / 'scripts/one_off' / name
        V.require(hashes.digest(path) == digest, f'Unavailable primary binding changed: {name}')
    return {'job': key_for(job), 'reason': proof['reason'], 'verification': str(proof_path),
            'verification_sha256': hashes.digest(proof_path),
            'unavailable_sha256': hashes.digest(unavailable_path)}


def complete_accounting(keys, verified, unavailable, pending):
    """No completion based only on the subset that happens to exist today."""
    actual = [item['job'] for item in verified + unavailable]
    return not pending and len(actual) == len(keys) and len(set(actual)) == len(actual) and set(actual) == set(keys)


def build_inventory(out):
    # The builder owns .region_handoff.lock for its complete read/build/write.
    subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('build_multilevel_region_handoff_20261009.py')),
                    '--out', str(out)], cwd=R.ROOT, check=True)


def run(out, once=False, poll_seconds=60):
    out = Path(out).resolve()
    V.require(out == R.OUT.resolve(), 'REGION_OUTPUT and --out must name the same generation')
    ready = json.loads((out / 'READY.json').read_text())
    V.require(ready['model'] == R.MODEL, 'Staging is for another model')
    hashes = HashCache()
    ready_sha = hashes.digest(out / 'READY.json')
    jobs = sorted(R.jobs(), key=priority)
    keys = [key_for(job) for job in jobs]
    V.require(len(jobs) == EXPECTED_JOBS and len(set(keys)) == EXPECTED_JOBS,
              'Registered primary ladder differs from the expected 401 unique jobs')
    status_path = out / 'DIAGNOSTIC_DELIVERY_WATCH.json'
    status = dict(schema=SCHEMA, model=R.MODEL, complete=False, status='running',
                  input_ready_sha256=ready_sha, expected_primary_jobs=EXPECTED_JOBS,
                  watcher_code_sha256=hashes.digest(__file__),
                  verifier_code_sha256=hashes.digest(V.__file__), started_unix=time.time(),
                  direct_checks=True, priority='national, then city support30, then other city supports',
                  lattice_resolution_status='separate qualification; not certified by this watcher',
                  completion_definition='Every registered available primary has independently verified retained-v2 diagnostics; every unavailable primary has a current independent unavailability proof.')
    V.savej(status_path, status)
    completion_path = out / 'DIAGNOSTIC_DELIVERY_VERIFICATION_COMPLETE.json'
    if completion_path.exists():
        # A restart revalidates current inputs; an old success must not remain
        # an apparently current completion if this pass finds changed files.
        V.savej(completion_path, dict(status, status='revalidation_pending',
                                     previous_completion_sha256=hashes.digest(completion_path)))
    last_logged = None
    inventory_refreshed = False
    try:
        while True:
            V.require(hashes.digest(out / 'READY.json') == ready_sha, 'Staging changed while watching')
            V.require(hashes.digest(__file__) == status['watcher_code_sha256']
                      and hashes.digest(V.__file__) == status['verifier_code_sha256'],
                      'Verification code changed while watching; restart to load the new version')
            verified, unavailable, pending = [], [], []
            new_count = 0
            for index, (key, job) in enumerate(zip(keys, jobs)):
                level = out / 'regions' / key
                if (level / 'UNAVAILABLE.json').exists():
                    V.require(not (level / 'PRIMARY.json').exists(), f'Both available and unavailable primary: {key}')
                    excluded = verified_unavailable(level, job, out, ready_sha, hashes)
                    if excluded is not None:
                        unavailable.append(excluded)
                    else:
                        pending.append(dict(job=key, reason='awaiting independent unavailability proof'))
                    continue
                if not (level / 'PRIMARY.json').exists():
                    pending.append(dict(job=key, reason='primary not finished'))
                    continue
                diag_path = level / 'DIAGNOSTICS.json'
                if not diag_path.exists():
                    pending.append(dict(job=key, reason='diagnostics not finished'))
                    continue
                diagnostic = json.loads(diag_path.read_text())
                if diagnostic.get('diagnostic_binding', {}).get('method_version') != METHOD:
                    pending.append(dict(job=key, reason='retained-v2 numerical provenance not available'))
                    continue
                result = current_verified(level)
                if result is None:
                    status.update(current_job=key, updated_unix=time.time(), scan_visited=index,
                                  verified_diagnostic_count=len(verified), scan_complete=False)
                    V.savej(status_path, status)
                    messages = io.StringIO()
                    with contextlib.redirect_stdout(messages):
                        result = V.verify(level, out, direct_checks=True)
                    print(messages.getvalue(), end='', flush=True)
                    V.require(result and result.get('complete') and result.get('direct_checks'),
                              f'Retained diagnostic verification did not complete: {key}')
                    new_count += 1
                    build_inventory(out)
                    inventory_refreshed = True
                proof_path = level / 'DIAGNOSTICS_VERIFIED.json'
                verified.append(dict(job=key, verification=str(proof_path),
                                     verification_sha256=hashes.digest(proof_path),
                                     diagnostics_sha256=hashes.digest(diag_path),
                                     verified_at_unix=result['finished_unix']))
            if verified and not inventory_refreshed:
                build_inventory(out)
                inventory_refreshed = True
            status.update(updated_unix=time.time(), verified_diagnostic_count=len(verified),
                          independently_unavailable_count=len(unavailable), pending_count=len(pending),
                          newly_verified_this_pass=new_count, scan_complete=True, scan_visited=len(jobs),
                          pending=pending, unavailable=unavailable, verified=verified, current_job=None,
                          status='running' if new_count else 'waiting_for_completed_diagnostics')
            V.savej(status_path, status)
            counts = (len(verified), len(unavailable), len(pending))
            if counts != last_logged or new_count:
                print(json.dumps(dict(stage='diagnostic-delivery-watch-pass', verified=counts[0],
                                      unavailable=counts[1], pending=counts[2], newly_verified=new_count)), flush=True)
                last_logged = counts
            if complete_accounting(keys, verified, unavailable, pending):
                # Earlier checks in a long pass must still hold at final delivery.
                V.require(all(current_verified(out / 'regions' / item['job']) is not None
                              and hashes.digest(item['verification']) == item['verification_sha256']
                              for item in verified), 'A diagnostic verification changed during the final pass')
                V.require(all(verified_unavailable(out / 'regions' / key, job, out, ready_sha, hashes) == item
                              for item in unavailable for key, job in zip(keys, jobs) if key == item['job']),
                          'An unavailability proof changed during the final pass')
                completion = dict(status, status='complete', complete=True, completed_unix=time.time(),
                                  handoff=str(out / 'REGION_HANDOFF.json'),
                                  qualification='Numerical consistency under each verifier receipt\'s listed limits; lattice-resolution sensitivity and landscape interpretation remain separate.')
                V.savej(completion_path, completion)
                V.savej(status_path, completion)
                build_inventory(out)
                return completion
            if once:
                return status
            time.sleep(poll_seconds)
    except BaseException as error:
        status.update(status='failed', complete=False, failed_unix=time.time(),
                      error=f'{type(error).__name__}: {error}')
        V.savej(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=R.OUT)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    with (args.out / '.diagnostic_delivery_watch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.once)


if __name__ == '__main__':
    main()

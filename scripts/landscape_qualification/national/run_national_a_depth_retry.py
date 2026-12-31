#!/usr/bin/env python3
"""Execute the one registered, shared depth retry; never start search."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/home/jubooz/landscape_signatures')
A = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231')
SOURCES = {
    'national_a_cached_depth_retry.py': 'a1685067a260d115d58863f24fa789e66ea20d79dc0c9682939208286ab02a17',
    'national_a_unsupported_recall.py': 'f15d3a3f2db6a015c338c77a086459f5ebf74f30c519c7bb17691dd7f78f3964',
    'national_a_retrieval.py': 'a68a47f8609d3f1809d8636899c7688ad3681ad07ea0f9c717219e11e56ac563',
}


def save(value):
    path = A / 'depth_retry_job.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    lock = (A / 'depth_retry_job.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    registration = json.loads((A / 'retrieval/global_depth_escalation.json').read_text())
    assert registration['attempt_number'] == 1
    assert registration['depths'] == [8192, 12288, 16384]
    record = {'schema': 'national_a_depth_retry_job/1', 'status': 'running',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
              'source_sha256': SOURCES, 'threads': 8, 'depths': registration['depths'],
              'phases': [], 'automatic_search': False, 'automatic_successor': False}
    save(record)
    for label, filename, arguments in (
        ('original_cached_retry', 'national_a_cached_depth_retry.py', []),
        ('unsupported_cached_retry', 'national_a_unsupported_recall.py', ['qualify']),
    ):
        for name, expected in SOURCES.items():
            source = ROOT / 'scripts/landscape_qualification/national' / name
            assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        record['current_phase'] = label
        save(record)
        source = ROOT / 'scripts/landscape_qualification/national' / filename
        command = ['/usr/bin/time', '-v', '-o', str(A / f'{label}.time.txt'),
                   sys.executable, str(source), *arguments,
                   '--materialized', str(A / 'materialized'), '--out', str(A / 'retrieval'),
                   '--threads', '8', '--depths', '8192', '12288', '16384']
        start = time.monotonic()
        with (A / f'{label}.log').open('a') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record['phases'].append({'stage': label, 'returncode': result.returncode,
                                  'elapsed_seconds': time.monotonic() - start,
                                  'log': str(A / f'{label}.log'),
                                  'resources': str(A / f'{label}.time.txt')})
        if result.returncode:
            record['status'] = 'failed'
            save(record)
            raise SystemExit(result.returncode)
        save(record)
    original = json.loads((A / 'retrieval/qualification.json').read_text())
    supplemental = json.loads((A / 'retrieval/unsupported_qualification.json').read_text())
    assert original['depths'] == supplemental['depths'] == registration['depths']
    record['status'] = 'both_qualified_pending_parity' if original['admitted'] and supplemental['admitted'] else 'retrieval_unqualified_decision_required'
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save(record)


if __name__ == '__main__':
    main()

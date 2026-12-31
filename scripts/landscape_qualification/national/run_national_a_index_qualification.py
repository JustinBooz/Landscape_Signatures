#!/usr/bin/env python3
"""Finite operational wrapper: build registered indexes, then measure recall."""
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
SOURCE = ROOT / 'scripts/landscape_qualification/national/national_a_retrieval.py'
EXPECTED = 'a68a47f8609d3f1809d8636899c7688ad3681ad07ea0f9c717219e11e56ac563'


def save(value):
    path = A / 'index_qualification_job.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    lock = (A / 'index_qualification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED
    assert json.loads((A / 'materialized/status.json').read_text())['complete']
    assert json.loads((A / 'retrieval/payload_check_000000.json').read_text())
    assert (A / 'retrieval/benchmark.json').exists()
    record = {'schema': 'national_a_index_qualification_job/1', 'status': 'running',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
              'retrieval_source_sha256': EXPECTED, 'threads': 8, 'phases': [],
              'automatic_search': False, 'automatic_successor': False}
    save(record)
    for stage in ('build-index', 'qualify'):
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED
        record['current_phase'] = stage
        save(record)
        start = time.monotonic()
        command = ['/usr/bin/time', '-v', '-o', str(A / f'{stage}.time.txt'),
                   sys.executable, str(SOURCE), stage, '--materialized', str(A / 'materialized'),
                   '--out', str(A / 'retrieval'), '--threads', '8']
        with (A / f'{stage}.log').open('a') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record['phases'].append({'stage': stage, 'returncode': result.returncode,
                                  'elapsed_seconds': time.monotonic() - start,
                                  'log': str(A / f'{stage}.log'),
                                  'resources': str(A / f'{stage}.time.txt')})
        if result.returncode:
            record['status'] = 'failed'
            save(record)
            raise SystemExit(result.returncode)
        save(record)
    result = json.loads((A / 'retrieval/qualification.json').read_text())
    record['status'] = 'qualified_pending_search' if result['admitted'] else 'qualification_failed_pending_diagnosis'
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save(record)


if __name__ == '__main__':
    main()

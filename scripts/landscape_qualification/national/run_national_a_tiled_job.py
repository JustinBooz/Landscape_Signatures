"""Run a reviewed finite tiled-retrieval plan and persist phase receipts."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    for entry in plan['sources']:
        if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError(f"Reviewed source changed: {entry['path']}")
    started = time.monotonic()
    status = {'schema': 'national_a_tiled_job/1', 'status': 'running',
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'plan': str(args.plan), 'pid': os.getpid(), 'phases': [],
              'heartbeat': 'paused', 'automatic_national_search': False}
    attempt = int(plan.get('attempt', 1))
    status_path = root / f'job_attempt{attempt}.json'
    if status_path.exists():
        raise FileExistsError('Use the retained phase checkpoints in a new reviewed attempt plan.')
    save(status_path, status)
    for phase in plan['phases']:
        name = phase['name']
        status['current_phase'] = name
        save(status_path, status)
        log_path = root / f'{name}_attempt{attempt}.log'
        cost_path = root / f'{name}_attempt{attempt}.time.txt'
        t0 = time.monotonic()
        with log_path.open('w') as log:
            result = subprocess.run(['/usr/bin/time', '-v', '-o', str(cost_path),
                                     *phase['argv']], stdout=log, stderr=subprocess.STDOUT,
                                    cwd=plan['cwd'], env={**os.environ, **plan.get('env', {})})
        status['phases'].append({'stage': name, 'returncode': result.returncode,
                                 'elapsed_seconds': time.monotonic() - t0,
                                 'log': str(log_path), 'resources': str(cost_path)})
        status['elapsed_seconds'] = time.monotonic() - started
        save(status_path, status)
        print(json.dumps(status['phases'][-1]), flush=True)
        if result.returncode:
            status.update(status='failed', error=f'{name} exited {result.returncode}')
            break
    else:
        status.update(status='execution_complete_pending_independent_handoff', current_phase=None)
    status['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(status_path, status)
    return 1 if status['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())

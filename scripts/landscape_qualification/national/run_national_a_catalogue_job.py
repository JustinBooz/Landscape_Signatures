"""Run one admitted catalogue attempt with durable resources and no auto-retry."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

from run_national_a_tiled_job import cgroup_resources


def save(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    attempt = int(plan['attempt'])
    path = root / f'production_attempt{attempt}.json'
    # Exclusive claim is deliberately separate from replaceable progress.
    claim = root / f'production_attempt{attempt}.claim'
    with claim.open('x') as handle:
        handle.write(str(os.getpid()))
    status = {'schema': 'national_a_catalogue_job/1', 'status': 'preflight',
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'plan': str(args.plan), 'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
              'pid': os.getpid(), 'attempt': attempt, 'workers': plan['workers'],
              'heartbeat': 'paused', 'automatic_successor': False}
    started = time.monotonic()
    child = None
    requested_stop = False

    def forward_stop(signum, _frame):
        nonlocal requested_stop
        requested_stop = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    signal.signal(signal.SIGTERM, forward_stop)
    signal.signal(signal.SIGINT, forward_stop)
    try:
        for entry in plan['sources']:
            if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError(f"Reviewed source changed: {entry['path']}")
        save(path, status)
        log_path = root / f'production_attempt{attempt}.log'
        with log_path.open('x') as log:
            if requested_stop:
                status['status'] = 'stopped_before_launch'
            else:
                child = subprocess.Popen(plan['argv'], stdout=log, stderr=subprocess.STDOUT,
                                         cwd=plan['cwd'], env={**os.environ, **plan.get('env', {})})
                if requested_stop and child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                status.update(status='running', writer_pid=child.pid, log=str(log_path))
                while True:
                    status['elapsed_seconds'] = time.monotonic() - started
                    status['resources'] = cgroup_resources()
                    progress = Path(plan['progress'])
                    if progress.exists():
                        status['catalogue_progress'] = json.loads(progress.read_text())
                    save(path, status)
                    try:
                        returncode = child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                status['returncode'] = returncode
                progress = Path(plan['progress'])
                final = json.loads(progress.read_text()) if progress.exists() else {}
                status['catalogue_progress'] = final
                if returncode:
                    status['status'] = 'failed'
                elif final.get('complete'):
                    status['status'] = 'numerical_complete_pending_final_handoff'
                else:
                    status['status'] = 'paused_incomplete'
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            child.wait()
        status.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        status.update(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-started,
                      resources=cgroup_resources(),
                      child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        save(path, status)
    print(json.dumps({'status': status['status'], 'receipt': str(path)}), flush=True)
    return 1 if status['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())

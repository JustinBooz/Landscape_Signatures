"""Run the frozen descriptive correction through its independent gate."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan['evidence_root'])
    path = root / 'descriptive_job.json'
    lock = (root / 'descriptive_job.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = json.loads(path.read_text()) if path.exists() else None
    attempt = 1 if previous is None else previous.get('attempt', 1) + 1
    if attempt > 2:
        raise RuntimeError('One targeted job retry exhausted')
    state = {'schema': 'national_a_descriptive_job/1', 'status': 'running',
             'started_utc': datetime.now(timezone.utc).isoformat(),
             'pid': os.getpid(), 'plan': str(args.plan), 'phases': [],
             'automatic_successor': False, 'heartbeat': 'paused',
             'attempt': attempt, 'previous_attempt': previous}

    def save():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        os.replace(temporary, path)

    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    started = time.monotonic()
    try:
        for phase in plan['phases']:
            for source, expected in plan['source_sha256'].items():
                if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f'Execution source changed: {source}')
            name = phase['name']
            state['current_phase'] = name
            save()
            log = root / f'descriptive_{name}_attempt{attempt}.log'
            resources = root / f'descriptive_{name}_attempt{attempt}.time.txt'
            command = ['/usr/bin/time', '-v', '-o', str(resources), *phase['command']]
            t0 = time.monotonic()
            with log.open('a') as stream:
                result = subprocess.run(command, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, cwd=plan['cwd'])
            state['phases'].append({'stage': name, 'returncode': result.returncode,
                                    'elapsed_seconds': time.monotonic() - t0,
                                    'log': str(log), 'resources': str(resources)})
            save()
            if result.returncode:
                raise RuntimeError(f'{name} exited with {result.returncode}')
            for gate in phase.get('receipt_gates', []):
                receipt = json.loads(Path(gate['path']).read_text())
                for key, expected in gate['equals'].items():
                    if receipt.get(key) != expected:
                        raise RuntimeError(f'{name}: receipt {key} does not equal {expected!r}')
        state.update(status='descriptive_fields_complete_pending_map', current_phase=None)
    except Exception as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state.update(elapsed_seconds=time.monotonic() - started,
                     finished_utc=datetime.now(timezone.utc).isoformat())
        save()


if __name__ == '__main__':
    main()

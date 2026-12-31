"""Finite national A field job: gather, real fixture, independent gate, fields.

No agent polling, new package, scheduler or automatic retrieval launch. A failed
phase stops immediately and leaves its exit status and log in the evidence root.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
DEFAULT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
               'national_network_conditioning_20261230/package_a_national_20261231')


def save(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    materializer = HERE / 'national_a_materialize.py'
    checker = HERE / 'check_national_a_materialize.py'
    output = root / 'materialized'
    common = [sys.executable, str(materializer)]
    phases = [
        ('prepare', common + ['prepare', '--output', str(output), '--chunk-size', '512']),
        ('gather', common + ['gather', '--output', str(output)]),
        ('fixture', common + ['fixture', '--output', str(output),
                             '--qualification-anchor-ids', str(root / 'review/qualification_anchor_ids.npy')]),
        ('independent_check', [sys.executable, str(checker), '--root', str(root),
                               '--fixture', str(root / 'code_check/fixture/chunk_000000.npz'),
                               '--bank-manifest', str(output / 'bank_receipt.json')]),
        ('contexts', common + ['contexts', '--output', str(output), '--workers', str(args.workers),
                              '--chunk-size', '512']),
    ]
    with (root / 'fields_job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'schema': 'national_a_fields_job/1', 'status': 'running',
                 'started_utc': utc(), 'pid': os.getpid(), 'workers': args.workers,
                 'target_anchors': 1298354, 'radii_m': [100, 250, 500, 1000],
                 'heartbeat': 'PAUSED', 'package_complete': False,
                 'automatic_successor': False, 'phases': [],
                 'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (Path(__file__), materializer, checker)}}
        started = time.monotonic()
        state_path = root / 'fields_job.json'
        for name, command in phases:
            state['current_phase'] = name
            state['updated_utc'] = utc()
            save(state_path, state)
            for filename, expected in state['source_sha256'].items():
                if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != expected:
                    state.update(status='failed', failed_phase='source_binding', updated_utc=utc())
                    save(state_path, state)
                    raise SystemExit('Execution source changed after job start')
            log = root / f'fields_{name}.log'
            t0 = time.monotonic()
            with log.open('a') as stream:
                result = subprocess.run(command, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False)
            receipt = {'name': name, 'returncode': result.returncode, 'log': str(log),
                       'elapsed_s': time.monotonic() - t0, 'finished_utc': utc()}
            state['phases'].append(receipt)
            if result.returncode:
                state.update(status='failed', elapsed_s=time.monotonic() - started,
                             failed_phase=name, updated_utc=utc())
                save(state_path, state)
                raise SystemExit(result.returncode)
            if name == 'independent_check':
                # Exit success alone is insufficient; the independent evidence must agree.
                try:
                    check = json.loads((root / 'review/independent_materialization_check.json').read_text())
                except (OSError, ValueError):
                    check = {}
                if check.get('status') not in ('PASS', 'pass', 'passed'):
                    state.update(status='failed', failed_phase='independent_check_receipt',
                                 updated_utc=utc(), elapsed_s=time.monotonic() - started)
                    save(state_path, state)
                    raise SystemExit('Independent materialization receipt did not pass')
            if name == 'contexts':
                try:
                    fields = json.loads((output / 'status.json').read_text())
                except (OSError, ValueError):
                    fields = {}
                if fields.get('rows_completed') != state['target_anchors'] or fields.get('fixture'):
                    state.update(status='failed', failed_phase='field_completion_receipt',
                                 updated_utc=utc(), elapsed_s=time.monotonic() - started)
                    save(state_path, state)
                    raise SystemExit('Field completion receipt does not cover the full target')
        state.update(status='fields_complete_pending_review_and_retrieval',
                     current_phase=None, updated_utc=utc(),
                     elapsed_s=time.monotonic() - started)
        save(state_path, state)


if __name__ == '__main__':
    main()

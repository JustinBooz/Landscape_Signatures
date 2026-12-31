#!/usr/bin/env python3
"""Observe one named pilot command; no scheduling or successor execution."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def allocation(root):
    logical = allocated = files = 0
    for folder, _, names in os.walk(root):
        for name in names:
            p = Path(folder) / name
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue  # atomic temporary-file replacement between samples
            logical += st.st_size
            allocated += st.st_blocks * 512
            files += 1
    return dict(logical_bytes=logical, allocated_bytes=allocated, files=files)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--stage', required=True)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command or not a.stage.replace('_', '').isalnum():
        ap.error('A safe stage label and a command are required')
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / (a.stage + '_outer.json')
    log = root / (a.stage + '.log')
    timefile = root / (a.stage + '_time.txt')
    if receipt.exists() or log.exists() or timefile.exists():
        raise FileExistsError('A stage already exists; retain it and name a diagnosed retry explicitly')
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    before = allocation(root)
    before_free = shutil.disk_usage(root).free
    peaks = dict(before)
    min_free = before_free
    started = time.monotonic()
    with log.open('x') as out:
        proc = subprocess.Popen(['/usr/bin/time', '-v', '-o', str(timefile), *command],
                                stdout=out, stderr=subprocess.STDOUT)
        (root / (a.stage + '_process.json')).write_text(json.dumps({
            'pid': proc.pid, 'started_at': started_at, 'command': command}, indent=2) + '\n')
        samples = 0
        while True:
            current = allocation(root)
            for key in peaks:
                peaks[key] = max(peaks[key], current[key])
            min_free = min(min_free, shutil.disk_usage(root).free)
            samples += 1
            if proc.poll() is not None:
                break
            time.sleep(5)
    result = {
        'schema': 'step10_outer_observer/1', 'stage': a.stage,
        'started_at': started_at, 'returncode': proc.returncode,
        'elapsed_seconds_including_memory_gate_and_process_startup': time.monotonic() - started,
        'command': command, 'before': before, 'after': allocation(root),
        'observed_peak': peaks, 'disk_free_before_bytes': before_free,
        'minimum_observed_disk_free_bytes': min_free, 'samples': samples,
        'sample_interval_seconds': 5,
        'scope': 'This pilot directory only, including temporary files while observed. '
                 'Five-second sampling is a lower bound on instantaneous peaks; '
                 'filesystem free-space changes may include unrelated host work.',
        'time_receipt': str(timefile), 'log': str(log),
    }
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'stage': a.stage, 'returncode': proc.returncode,
                      'elapsed_seconds': result['elapsed_seconds_including_memory_gate_and_process_startup']}))
    raise SystemExit(proc.returncode)


if __name__ == '__main__':
    main()

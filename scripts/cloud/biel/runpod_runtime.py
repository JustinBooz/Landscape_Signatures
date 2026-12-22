"""Restore the frozen student conda runtime inside a Runpod Pod, without Docker.

Does not rent resources, install packages, extract teachers or start training.
The original absolute conda prefix resolves to a persistent, hash-bound directory.
Use the template's Python only to run this stdlib bootstrap; workloads use conda.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

PREFIX = Path('/home/jubooz/anaconda3/envs/baukultur_vpr')
RUNTIME_SHA = 'c2ee488adc6ba6bff236a33c056e29ff3ded21cf772032a21200bd4df5fb582e'


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def restore(archive, expected, workspace, prefix=PREFIX, label='baukultur_vpr',
            scope='student runtime; teacher runtime not included'):
    """Hash first, preserve foreign prefixes, and recover only our own scratch."""
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('expected SHA-256 must be a lowercase 64-character digest')
    workspace = workspace.resolve(strict=True)
    if not label or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in label):
        raise ValueError('unsafe runtime label')
    target = workspace / 'environments' / (label + '-' + expected[:16])
    def check_prefix():
        if prefix.is_symlink():
            if prefix.resolve() != target:
                raise ValueError(f'preserving existing prefix pointing elsewhere: {prefix}')
        elif prefix.exists():
            raise ValueError(f'preserving existing environment: {prefix}')
    target.parent.mkdir(exist_ok=True)
    with (target.parent / '.restore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_prefix()
        marker = target / '.biel_runtime.json'
        if target.exists():
            if not marker.exists() or json.loads(marker.read_text()).get('archive_sha256') != expected:
                raise ValueError('existing runtime lacks the matching completion receipt')
        else:
            if checksum(archive) != expected:
                raise ValueError('runtime archive SHA-256 mismatch; nothing extracted')
            partial = target.with_name(target.name + '.partial')
            owner = partial / '.biel_restore_owner'
            if partial.exists():
                if not owner.is_file() or owner.read_text() != expected:
                    raise ValueError('preserving unrecognized partial directory')
                shutil.rmtree(partial)
            partial.mkdir()
            owner.write_text(expected)
            # The pinned archive is trusted, but still reject path traversal and
            # outward links. Do not relax this if an editable dependency fails.
            with tarfile.open(archive, 'r:gz') as tf:
                if not hasattr(tarfile, 'data_filter'):
                    raise RuntimeError('bootstrap needs Python with tarfile.data_filter')
                tf.extractall(partial, filter='data')
            if not (partial / 'bin/python').exists():
                raise ValueError('archive has no conda Python')
            atomic_json(partial / '.biel_runtime.json', {
                'archive_sha256': expected, 'original_prefix': str(prefix),
                'scope': scope,
            })
            os.replace(partial, target)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        check_prefix()
        if not prefix.is_symlink():
            prefix.symlink_to(target, target_is_directory=True)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', required=True, type=Path)
    ap.add_argument('--workspace', default=Path('/workspace/biel'), type=Path)
    ap.add_argument('--sha256', default=RUNTIME_SHA)
    a = ap.parse_args()
    if not os.environ.get('RUNPOD_POD_ID'):
        raise SystemExit('Run this on the allocated Runpod Pod, not the local workstation')
    if not Path('/workspace').is_mount():
        raise SystemExit('/workspace must be mounted persistent storage, not the container disk')
    a.workspace = a.workspace.resolve()
    if not a.workspace.is_relative_to(Path('/workspace')):
        raise SystemExit('workspace must be below the persistent /workspace mount')
    a.workspace.mkdir(parents=True, exist_ok=True)
    receipt_path = a.workspace / 'runpod_runtime_receipt.json'
    attempt = dict(status='runtime_smoke_pending', pod_id=os.environ['RUNPOD_POD_ID'],
                   runtime_sha256=a.sha256, bootstrap_sha256=checksum(Path(__file__)),
                   started_unix=time.time(), teacher_extraction='not_run', training='not_run',
                   destination_numerical_parity='not_run', empirical_validation='not_run',
                   human_validation='not_run')
    # Invalidate any earlier Pod's smoke result before trying this attachment.
    atomic_json(receipt_path, attempt)
    started = time.monotonic()
    target = restore(a.archive, a.sha256, a.workspace)
    probe = '''
import json, sys, numpy, pandas, pyarrow, scipy, sklearn, torch
assert torch.cuda.is_available(), 'CUDA unavailable in restored conda runtime'
assert torch.cuda.device_count() == 1, 'expected one visible GPU'
name = torch.cuda.get_device_name(0)
assert 'H100' in name, f'expected H100, got {name}'
assert torch.cuda.get_device_capability(0) == (9, 0), 'unexpected GPU capability'
x = torch.arange(16, device='cuda', dtype=torch.float32).reshape(4, 4)
y = x @ x.T
assert torch.isfinite(y).all().item()
torch.cuda.synchronize()
print(json.dumps(dict(python=sys.version, prefix=sys.prefix, torch=torch.__version__,
    cuda=torch.version.cuda, gpu=name, capability=list(torch.cuda.get_device_capability(0)),
    vram_bytes=torch.cuda.get_device_properties(0).total_memory,
    numpy=numpy.__version__, pandas=pandas.__version__, pyarrow=pyarrow.__version__,
    scipy=scipy.__version__, sklearn=sklearn.__version__)))
'''
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PATH'] = str(PREFIX / 'bin') + ':' + env.get('PATH', '')
    result = subprocess.run([str(PREFIX / 'bin/python'), '-s', '-c', probe],
                            env=env, capture_output=True, text=True, check=True)
    receipt = dict(status='runtime_smoke_passed', pod_id=os.environ['RUNPOD_POD_ID'],
                   runtime_sha256=a.sha256, environment=str(target),
                   elapsed_seconds=time.monotonic() - started,
                   free_disk_bytes=shutil.disk_usage(a.workspace).free,
                   probe=json.loads(result.stdout), teacher_extraction='not_run',
                   training='not_run', destination_numerical_parity='not_run',
                   empirical_validation='not_run', human_validation='not_run')
    receipt['bootstrap_sha256'] = attempt['bootstrap_sha256']
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()

"""Stable hardlink snapshot + verified atomic local recovery. Never stops pods.

Run `snapshot --root ...` on the pod; `pull` runs on the workstation. Repeating
pull is bounded: only the latest snapshot is kept remotely and one last-good
copy locally. The pipeline writes checkpoints/receipts by atomic replacement.
No teacher archives, API keys, temporary checkpoints or outer outcomes copied.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid

from common import save_json, sha
from upload_budget_bundle import ssh_command


def snapshot(root):
    root = Path(root).resolve()
    target = root / 'backup_snapshot'
    with (root / '.backup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            if not (target / '.biel_backup_owned').exists():
                raise ValueError('preserve foreign snapshot directory')
            shutil.rmtree(target)
        target.mkdir()
        (target / '.biel_backup_owned').touch()
        paths = list(root.glob('*.json'))
        fit = root / 'fit'
        paths += list(fit.glob('*.json')) + list(fit.glob('*.npy'))
        paths += [p for p in (fit / 'latest.pt', fit / 'best_model.pt', fit / 'full_model.pt') if p.exists()]
        files = {}
        for p in sorted(set(paths)):
            if p.is_symlink() or not p.is_file():
                raise ValueError('refuse symlink/nonfile in output recovery')
            name = str(p.relative_to(root))
            dst = target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst)  # stays stable if the writer replaces p
            files[name] = dict(bytes=dst.stat().st_size, sha256=sha(dst))
        rec = dict(status='stable_snapshot', files=files, source_root=str(root),
                   run_binding_sha256=sha(root / 'guard.json') if (root / 'guard.json').exists() else None)
        save_json(target / 'snapshot.json', rec)
    return rec


def verify_and_promote(staging, out):
    staging, out = Path(staging), Path(out)
    rec = json.loads((staging / 'snapshot.json').read_text())
    for name, item in rec['files'].items():
        p = Path(name)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('unsafe backup path')
        src = staging / p
        if src.is_symlink() or src.stat().st_size != item['bytes'] or sha(src) != item['sha256']:
            raise ValueError('failed backup checksum: ' + name)
    current = out / 'current'
    if current.exists() and not current.is_symlink():
        raise ValueError('preserve foreign backup destination')
    previous = current.resolve() if current.is_symlink() else None
    if previous is not None:
        old = json.loads((previous / 'verified_backup.json').read_text())
        if (old['source_root'], old.get('run_binding_sha256')) != (rec['source_root'], rec.get('run_binding_sha256')):
            raise ValueError('different run: use a different local backup directory')
    generations = out / 'generations'
    generations.mkdir(parents=True, exist_ok=True)
    target = generations / uuid.uuid4().hex
    save_json(staging / 'verified_backup.json', dict(rec, status='verified_local_backup'))
    os.replace(staging, target)
    switch = out / 'current.next'
    if switch.is_symlink():
        if not switch.resolve().is_relative_to(generations.resolve()):
            raise ValueError('preserve foreign pending backup pointer')
        switch.unlink()
    switch.symlink_to(target.relative_to(out), target_is_directory=True)
    os.replace(switch, current)  # publish all files and the receipt in ONE step
    # Keep both the new and previous fully verified generations.
    for old in generations.iterdir():
        if old not in (target, previous) and (old / 'verified_backup.json').is_file():
            shutil.rmtree(old)
    return rec


def pull(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.backup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ssh = ssh_command(a.host, a.port, a.key)
        endpoint = 'root@' + a.host
        root = Path(a.remote_root)
        if not root.is_relative_to('/workspace') or '..' in root.parts:
            raise ValueError('explicit workspace source required')
        subprocess.run(ssh + [endpoint, shlex.join(['python3', str(root / 'package/tools/checkpoint_backup.py'),
                                                  'snapshot', '--root', str(root)])], check=True)
        with tempfile.TemporaryDirectory(prefix='.incoming-', dir=out) as d:
            subprocess.run(['rsync', '-a', '--protect-args', '-e', shlex.join(ssh),
                            endpoint + ':' + str(root / 'backup_snapshot') + '/', d + '/'], check=True)
            rec = verify_and_promote(d, out)
        print(json.dumps(dict(status='verified_local_backup', files=len(rec['files']),
                              bytes=sum(x['bytes'] for x in rec['files'].values()))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('snapshot'); p.add_argument('--root', required=True, type=Path)
    p = sub.add_parser('pull')
    p.add_argument('--host', required=True); p.add_argument('--port', required=True, type=int)
    p.add_argument('--key', default=Path('~/.ssh/id_ed25519'), type=Path)
    p.add_argument('--remote-root', default='/workspace/biel-v3-100')
    p.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    if a.action == 'snapshot':
        r = snapshot(a.root)
        print(json.dumps(dict(status=r['status'], files=len(r['files']))))
    else:
        pull(a)

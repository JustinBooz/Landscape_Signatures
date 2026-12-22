"""Small, provider-independent integrity helpers for the Biel migration bundle."""
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def verified_manifest(root, full=False):
    """Full verification once after transfer; cheap stat-bound checks before each job.

    Stat caching is only for an immutable, trusted local volume. A different path,
    changed stat, or modified manifest requires a new full checksum verification.
    """
    root = Path(root).resolve()
    mp = root / 'manifest.json'
    man = json.loads(mp.read_text())
    if man.get('status') != 'complete':
        raise ValueError('bundle is incomplete')
    stamp = {'root': str(root), 'manifest_sha256': sha(mp), 'files': {}}
    for name, entry in man['files'].items():
        p = root / name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('unsafe manifest path')
        s = p.stat()
        if s.st_size != entry['bytes']:
            raise ValueError(f'size mismatch: {name}')
        if full and sha(p) != entry['sha256']:
            raise ValueError(f'checksum mismatch: {name}')
        stamp['files'][name] = [s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    receipt = root / 'verified_local.json'
    if full:
        save_json(receipt, stamp)
    elif not receipt.exists() or json.loads(receipt.read_text()) != stamp:
        raise ValueError('run verify.py on this copy first; input identity/stat changed')
    return man


def asset_snapshot(root, receipt, full=False):
    """Hash immutable teachers once per launch, stat-check in each GPU process."""
    root=Path(root).resolve();rec=json.loads((root/'assets.json').read_text())
    stamp=dict(root=str(root),manifest_sha256=sha(root/'assets.json'),files={})
    for name,entry in rec['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('unsafe asset path')
        p=root/name;s=p.stat();before=(s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if full and sha(p)!=entry['sha256']:raise ValueError('teacher asset checksum mismatch: '+name)
        s=p.stat();after=(s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if before!=after:raise ValueError('teacher asset changed while verifying')
        stamp['files'][name]=list(after)
    if full:save_json(receipt,stamp)
    elif not Path(receipt).exists() or json.loads(Path(receipt).read_text())!=stamp:
        raise ValueError('teacher asset snapshot changed')
    return rec

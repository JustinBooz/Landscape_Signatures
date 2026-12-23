#!/usr/bin/env python3
"""Read-only, resumable full checksum certification of the two frozen Biel bundles.

No original file or original verification receipt is changed. Both copies are
hashed; stat-bound journal entries permit restart without repeating verified I/O.
Only manifest-enumerated teacher payloads are eligible for later consolidation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import time

SOURCE = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle')
DUPLICATE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
MANIFEST_SHA = '0ec91e55bb26acf7d7abe948b0b815f372ee59e9e5471591da75bb58756b864c'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stamp(path):
    s = path.stat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f'not a regular file: {path}')
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns,
            'ctime_ns': s.st_ctime_ns, 'device': s.st_dev,
            'inode': s.st_ino, 'nlink': s.st_nlink, 'allocated': s.st_blocks * 512}


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def safe_name(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('unsafe manifest member')
    return p


def hash_bound(path, expected, before):
    actual = sha(path)
    after = stamp(path)
    if before != after:
        raise ValueError(f'input changed during hashing: {path}')
    if actual != expected:
        raise ValueError(f'checksum mismatch: {path}')
    return actual


def verify(source, duplicate, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "verification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _verify(source, duplicate, out)


def _verify(source, duplicate, out):
    if source.resolve() == duplicate.resolve():
        raise ValueError('same bundle roots')
    for root in (source, duplicate):
        if sha(root / 'manifest.json') != MANIFEST_SHA:
            raise ValueError('unexpected manifest identity')
        if (root / 'teacher').is_symlink():
            raise ValueError('teacher path already redirected; inspect prior migration')
    manifest = json.loads((source / 'manifest.json').read_text())
    files = manifest['files']
    teacher = {n for n in files if n.startswith('teacher/')}
    for root in (source, duplicate):
        present = set()
        for parent, dirs, names in os.walk(root / 'teacher', followlinks=False):
            if any((Path(parent) / d).is_symlink() for d in dirs):
                raise ValueError('unexpected directory symlink in teacher')
            for name in names:
                p = Path(parent) / name
                if p.is_symlink():
                    raise ValueError('unexpected teacher file symlink')
                present.add(str(p.relative_to(root)))
        if present != teacher:
            raise ValueError(f'teacher membership differs at {root}')
    journal = out / 'verified_files.jsonl'
    done = {}
    if journal.exists():
        # An interrupted final append is not evidence and is truncated first.
        raw = journal.read_bytes()
        lines = raw.splitlines(keepends=True)
        valid = 0
        for i, line in enumerate(lines):
            if not line.endswith(b"\n"):
                # Even valid JSON is not a complete append without its delimiter.
                if i != len(lines) - 1:
                    raise ValueError("unterminated middle journal record")
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise
                break
            done[rec['name']] = rec
            valid += len(line)
        if valid != len(raw):
            with journal.open('r+b') as f:
                f.truncate(valid)
                f.flush(); os.fsync(f.fileno())
    start = time.monotonic()
    total = sum(e['bytes'] for e in files.values())
    fresh = 0; counted = 0; resumed = 0; teacher_allocated = 0
    last_report = start
    all_records = []
    with journal.open('a') as log, ThreadPoolExecutor(max_workers=2) as pool:
        for i, (name, entry) in enumerate(files.items(), 1):
            rel = safe_name(name)
            paths = [source / rel, duplicate / rel]
            before = [stamp(p) for p in paths]
            if any(s['size'] != entry['bytes'] for s in before):
                raise ValueError(f'size mismatch: {name}')
            previous = done.get(name)
            if previous and previous.get('sha256') == entry['sha256'] and previous.get('stamps') == before:
                rec = previous; resumed += 1
            else:
                futures = [pool.submit(hash_bound, p, entry['sha256'], s) for p, s in zip(paths, before)]
                for future in futures:
                    future.result()
                rec = {'name': name, 'bytes': entry['bytes'], 'sha256': entry['sha256'], 'stamps': before}
                log.write(json.dumps(rec, separators=(',', ':')) + '\n')
                fresh += entry['bytes'] * 2
            all_records.append(rec)
            counted += entry['bytes']
            if name in teacher:
                if before[0]['device'] == before[1]['device'] and before[0]['inode'] == before[1]['inode']:
                    raise ValueError('candidate is already a hardlink')
                if before[1]['nlink'] != 1:
                    raise ValueError('duplicate teacher has extra hardlinks; savings require new audit')
                teacher_allocated += before[1]['allocated']
            now = time.monotonic()
            if now - last_report >= 15 or i == len(files):
                log.flush(); os.fsync(log.fileno())
                progress = {'status': 'verifying', 'files': i, 'total_files': len(files),
                            'logical_bytes_verified_per_copy': counted, 'total_bytes_per_copy': total,
                            'percent': 100 * counted / total, 'fresh_read_bytes': fresh,
                            'elapsed_seconds': now - start, 'resumed_files': resumed}
                atomic_json(out / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
                last_report = now
        log.flush(); os.fsync(log.fileno())
    # A complete second stat sweep closes the verification interval.
    for rec in all_records:
        if rec['stamps'] != [stamp(source / rec['name']), stamp(duplicate / rec['name'])]:
            raise ValueError(f'file changed before final certificate: {rec["name"]}')
    result = {'status': 'verified_no_mutation', 'source': str(source), 'duplicate': str(duplicate),
              'manifest_sha256': MANIFEST_SHA, 'files': len(files), 'bytes_per_copy': total,
              'teacher_files': len(teacher), 'teacher_bytes': sum(files[n]['bytes'] for n in teacher),
              'teacher_allocated_bytes': teacher_allocated, 'fresh_read_bytes': fresh,
              'resumed_files': resumed, 'elapsed_seconds': time.monotonic()-start,
              'journal_sha256': sha(journal), 'script_sha256': sha(Path(__file__)),
              'retirement_not_performed': True}
    atomic_json(out / 'verification.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(SOURCE, DUPLICATE, args.out)

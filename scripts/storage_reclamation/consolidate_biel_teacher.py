#!/usr/bin/env python3
"""Retire a fully certified Biel teacher duplicate with durable, resumable receipts.

The canonical teacher and all derived arrays remain unchanged. The old public
teacher path becomes a symlink; real readers must pass before exact-list unlink.
"""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

import verify_biel_duplicate as V

REPO = Path(__file__).resolve().parents[2]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    sync_dir(path.parent)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2)+'\n').encode())


def exchange(a, b):
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.renameat2
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    if fn(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e), str(a))
    sync_dir(a.parent)


def health():
    with urllib.request.urlopen('http://127.0.0.1:8786/api/biel/v1/health', timeout=20) as r:
        status, body = r.status, json.load(r)
    with urllib.request.urlopen('http://127.0.0.1:8786/api/biel/v1/ready', timeout=20) as r:
        ready_status, ready = r.status, json.load(r)
    if status != 200 or body.get('status') != 'ok' or body.get('error') is not None:
        raise ValueError('service is not healthy: '+json.dumps(body))
    if ready_status != 200 or ready.get('ready') is not True:
        raise ValueError('service is not ready: '+json.dumps(ready))
    return {'http_status': status, 'body': body, 'ready': ready}


def writable_users(roots, identities=None):
    # Include open hardlink aliases by inode. Inaccessible processes are unknown;
    # this is advisory protection plus mandatory immediate certified stat checks.
    hits = []
    identities = set(identities or [])
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fds = list((proc/'fd').iterdir())
        except (FileNotFoundError, PermissionError):
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
                st = fd.stat()
                if (st.st_dev, st.st_ino) not in identities and not any(
                        target.startswith(str(root)+'/') for root in roots):
                    continue
                info = (proc/'fdinfo'/fd.name).read_text()
                flags = int(next(x.split()[1] for x in info.splitlines() if x.startswith('flags:')), 8)
                if flags & os.O_ACCMODE:
                    hits.append({'pid': int(proc.name), 'fd': fd.name, 'path': target})
            except (FileNotFoundError, PermissionError, StopIteration, ProcessLookupError):
                continue
    return hits


def reader_check():
    common = REPO/'v2_data/biel_full_local_20261013_r2/tools/common.py'
    spec = importlib.util.spec_from_file_location('_biel_integrity_reclamation', common)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    man = mod.verified_manifest(V.DUPLICATE, full=False)
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(REPO/'graph_pipeline/attention_lane'))
    from biel_visual_graph.archive import Bundle
    part = pd.read_parquet(V.DUPLICATE/'metadata/partition.parquet', columns=['global_index','provider','split'])
    train = part[part['split'].isin(['train', 0])]
    if len(train) == 0:
        raise ValueError('no explicitly training rows found')
    rows = train.groupby('provider', sort=True, dropna=False).head(2)['global_index'].astype(int).tolist()
    if not rows:
        raise ValueError('empty reader check')
    bundle = Bundle()
    values = {}
    for row in rows:
        t = bundle.teacher_row(row, light=False)
        h = hashlib.sha256()
        for name, value in sorted(t.items()):
            arr = np.asarray(value)
            if arr.dtype.hasobject:
                raise ValueError('unexpected object array')
            h.update(name.encode())
            h.update(arr.dtype.str.encode())
            h.update(json.dumps(arr.shape).encode())
            h.update(np.ascontiguousarray(arr).tobytes())
        values[str(row)] = h.hexdigest()
    return {'manifest_sha256': mod.sha(V.DUPLICATE/'manifest.json'),
            'manifest_files': len(man['files']), 'training_row_values': values,
            'protected_test_rows_read': 0}


def members(directory):
    result = set()
    if directory.is_symlink():
        raise ValueError('unexpected tree symlink: '+str(directory))
    if not directory.exists():
        return result
    for parent, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs+files:
            p = Path(parent)/name
            if p.is_symlink():
                raise ValueError('unexpected member symlink: '+str(p))
        for name in files:
            p = Path(parent)/name
            V.stamp(p)
            result.add('teacher/'+str(p.relative_to(directory)))
    return result


def dir_identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino]


def canonical_link(path):
    return path.is_symlink() and path.resolve() == (V.SOURCE/'teacher').resolve()


def consolidate(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out/'consolidation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _consolidate(out)


def _consolidate(out):
    cert = json.loads((out/'verification.json').read_text())
    if cert['status'] != 'verified_no_mutation' or cert['manifest_sha256'] != V.MANIFEST_SHA:
        raise ValueError('fresh full verification required')
    if cert['source'] != str(V.SOURCE) or cert['duplicate'] != str(V.DUPLICATE):
        raise ValueError('certificate root mismatch')
    journal = out/'verified_files.jsonl'
    if V.sha(journal) != cert['journal_sha256']:
        raise ValueError('journal changed')
    rows = {x['name']: x for x in map(json.loads, journal.read_text().splitlines())}
    manifest = json.loads((V.DUPLICATE/'manifest.json').read_text())
    if set(rows) != set(manifest['files']):
        raise ValueError('incomplete verification')
    for name, rec in rows.items():
        V.safe_name(name)
        entry = manifest['files'][name]
        if rec['sha256'] != entry['sha256'] or rec['bytes'] != entry['bytes']:
            raise ValueError('journal/manifest mismatch: '+name)
    for root in (V.SOURCE, V.DUPLICATE):
        if V.sha(root/'manifest.json') != V.MANIFEST_SHA:
            raise ValueError('manifest changed')
    teacher = V.DUPLICATE/'teacher'
    parked = V.DUPLICATE/'.teacher.retired_duplicate_20261223'
    planned = {n for n in rows if n.startswith('teacher/')}
    if not planned or members(V.SOURCE/'teacher') != planned:
        raise ValueError('canonical membership changed')
    # Canonical records and all nonteacher duplicate records must remain exact.
    for rec in rows.values():
        if V.stamp(V.SOURCE/rec['name']) != rec['stamps'][0]:
            raise ValueError('verified canonical input changed: '+rec['name'])
        if not rec['name'].startswith('teacher/') and V.stamp(V.DUPLICATE/rec['name']) != rec['stamps'][1]:
            raise ValueError('verified retained input changed: '+rec['name'])
    identities = {(s['device'], s['inode']) for n in planned for s in rows[n]['stamps']}
    if writable_users([V.SOURCE/'teacher', teacher, parked], identities):
        raise ValueError('a teacher writer is active')
    state_path = out/'transition.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    binding = {'source': str(V.SOURCE/'teacher'), 'stable_path': str(teacher),
               'parked_duplicate': str(parked), 'manifest_sha256': V.MANIFEST_SHA,
               'journal_sha256': cert['journal_sha256']}
    if state and any(state.get(k) != v for k, v in binding.items()):
        raise ValueError('transition identity mismatch')
    if state is None or state['phase'] == 'rolled_back_before_retirement':
        if teacher.is_symlink() or not teacher.is_dir() or parked.exists() or parked.is_symlink():
            raise ValueError('unrecorded or unexpected transition layout')
        if members(teacher) != planned:
            raise ValueError('unlisted or missing duplicate teacher files')
        for name in planned:
            if V.stamp(V.DUPLICATE/name) != rows[name]['stamps'][1]:
                raise ValueError('verified duplicate input changed: '+name)
        before = reader_check()
        before_health = health()
        old_receipt = (V.DUPLICATE/'verified_local.json').read_bytes()
        atomic_bytes(out/'verified_local.before.json', old_receipt)
        atomic_json(out/'reader_before.json', before)
        fresh = {'root': str(V.DUPLICATE.resolve()), 'manifest_sha256': V.MANIFEST_SHA,
                 'files': {n: [s['size'], s['mtime_ns'], s['ctime_ns']]
                           for n, rec in rows.items()
                           for s in [rec['stamps'][0 if n.startswith('teacher/') else 1]]}}
        atomic_json(out/'verified_local.after.json', fresh)
        fs = os.statvfs(V.DUPLICATE)
        state = dict(binding, phase='prepared', planned_files=len(planned),
                     duplicate_directory_identity=dir_identity(teacher),
                     free_before_bytes=fs.f_bavail*fs.f_frsize, before_health=before_health,
                     started_at=time.time(), before_receipt_sha256=V.sha(out/'verified_local.before.json'),
                     after_receipt_sha256=V.sha(out/'verified_local.after.json'),
                     reader_before_sha256=V.sha(out/'reader_before.json'))
        atomic_json(state_path, state)
    for name, key in [('verified_local.before.json','before_receipt_sha256'),
                      ('verified_local.after.json','after_receipt_sha256'),
                      ('reader_before.json','reader_before_sha256')]:
        if V.sha(out/name) != state[key]:
            raise ValueError('transition evidence changed: '+name)
    before = json.loads((out/'reader_before.json').read_text())
    fresh_bytes = (out/'verified_local.after.json').read_bytes()
    # Detect a successful rename even if the call subsequently failed in fsync.
    if teacher.is_dir() and not teacher.is_symlink():
        if state['phase'] != 'prepared' or dir_identity(teacher) != state['duplicate_directory_identity']:
            raise ValueError('unexpected original-tree state')
        if members(teacher) != planned:
            raise ValueError('duplicate membership changed')
        for name in planned:
            if V.stamp(V.DUPLICATE/name) != rows[name]['stamps'][1]:
                raise ValueError('duplicate changed before exchange: '+name)
        if parked.is_symlink():
            if not canonical_link(parked):
                raise ValueError('unexpected prepared symlink')
        elif parked.exists():
            raise ValueError('unexpected parked object')
        else:
            parked.symlink_to(V.SOURCE/'teacher', target_is_directory=True)
            sync_dir(parked.parent)
        try:
            health()
            exchange(teacher, parked)
            atomic_bytes(V.DUPLICATE/'verified_local.json', fresh_bytes)
            state['phase'] = 'switched'
            atomic_json(state_path, state)
            after = reader_check()
            after_health = health()
            if before != after:
                raise ValueError('reader parity failed')
            atomic_json(out/'reader_after.json', after)
            state.update(phase='readers_passed', after_health=after_health)
            atomic_json(state_path, state)
        except BaseException:
            # No unlink has been attempted. Restore from the actual layout.
            if canonical_link(teacher) and parked.is_dir() and not parked.is_symlink():
                if members(parked) != planned:
                    raise ValueError('cannot roll back an incomplete duplicate')
                try:
                    exchange(teacher, parked)
                except OSError:
                    if teacher.is_symlink() or not canonical_link(parked):
                        raise
                    sync_dir(teacher.parent)
            if teacher.is_symlink() or dir_identity(teacher) != state['duplicate_directory_identity']:
                raise ValueError('rollback requires manual layout inspection')
            atomic_bytes(V.DUPLICATE/'verified_local.json', (out/'verified_local.before.json').read_bytes())
            if canonical_link(parked):
                parked.unlink()
                sync_dir(parked.parent)
            state['phase'] = 'rolled_back_before_retirement'
            atomic_json(state_path, state)
            raise
    if not canonical_link(teacher):
        raise ValueError('stable teacher path is not canonical')
    if parked.is_symlink():
        raise ValueError('unexpected parked symlink after switch')
    if parked.exists() and dir_identity(parked) != state['duplicate_directory_identity']:
        raise ValueError('parked directory identity mismatch')
    remaining = members(parked)
    if not remaining <= planned:
        raise ValueError('unlisted parked files')
    if remaining != planned and state['phase'] not in ('retiring','complete'):
        raise ValueError('missing duplicate files before recorded retirement')
    for name in remaining:
        if V.stamp(parked/Path(name).relative_to('teacher')) != rows[name]['stamps'][1]:
            raise ValueError('parked input changed: '+name)
    atomic_bytes(V.DUPLICATE/'verified_local.json', fresh_bytes)
    if reader_check() != before:
        raise ValueError('resumed reader parity failed; canonical link retained')
    health()
    if state['phase'] == 'complete':
        if parked.exists():
            raise ValueError('completed transition still has parked data')
        print(json.dumps(state), flush=True)
        return state
    state['phase'] = 'retiring'
    atomic_json(state_path, state)
    retired = planned-remaining
    touched = set()
    with (out/'retired_files.jsonl').open('a') as log:
        for name in sorted(remaining):
            rec = rows[name]
            old = parked/Path(name).relative_to('teacher')
            if V.stamp(old) != rec['stamps'][1] or V.stamp(V.SOURCE/name) != rec['stamps'][0]:
                raise ValueError('input changed immediately before retirement: '+name)
            if not canonical_link(teacher):
                raise ValueError('canonical link changed')
            old.unlink()
            touched.add(old.parent)
            retired.add(name)
            log.write(json.dumps({'name': name, 'sha256': rec['sha256'],
                                  'allocated_bytes': rec['stamps'][1]['allocated']})+'\n')
            if len(retired) % 500 == 0:
                log.flush()
                os.fsync(log.fileno())
                for parent in touched:
                    sync_dir(parent)
                touched.clear()
                print(json.dumps({'retired_files': len(retired), 'total': len(planned)}), flush=True)
        log.flush()
        os.fsync(log.fileno())
        for parent in touched:
            sync_dir(parent)
    # Only empty directories; never a recursive-delete operation.
    if parked.exists():
        for parent, dirs, names in os.walk(parked, topdown=False):
            if names:
                raise ValueError('unexpected survivor in retired directory')
            Path(parent).rmdir()
        sync_dir(parked.parent)
    for name, rec in rows.items():
        if V.stamp(V.SOURCE/name) != rec['stamps'][0]:
            raise ValueError('canonical changed at final readback: '+name)
        if not name.startswith('teacher/') and V.stamp(V.DUPLICATE/name) != rec['stamps'][1]:
            raise ValueError('retained input changed at final readback: '+name)
    if reader_check() != before:
        raise ValueError('final reader parity failed')
    final_health = health()
    os.sync()
    fs = os.statvfs(V.DUPLICATE)
    free_after = fs.f_bavail*fs.f_frsize
    state.update(phase='complete', retired_files=len(planned),
                 retired_allocated_bytes=sum(rows[n]['stamps'][1]['allocated'] for n in planned),
                 retired_logical_bytes=sum(rows[n]['bytes'] for n in planned),
                 free_after_bytes=free_after,
                 observed_free_delta_bytes=free_after-state['free_before_bytes'],
                 final_health=final_health, finished_at=time.time(),
                 retained_unique_measurements=True, derived_arrays_moved=False,
                 script_sha256=V.sha(Path(__file__)))
    atomic_json(state_path, state)
    print(json.dumps(state), flush=True)
    return state


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute:
        raise SystemExit('No changes: --execute requires a fresh full verification certificate.')
    consolidate(a.out)

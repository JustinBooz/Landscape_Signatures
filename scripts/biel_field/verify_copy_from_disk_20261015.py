#!/usr/bin/env python
"""Verify the EXTERNAL_2 bundle copy from disk, not from the page cache: every manifest file is evicted from the cache
(posix_fadvise DONTNEED) before its size and sha256 are recomputed and compared with manifest.json, and evicted again
afterwards so a 496 GB scan does not push the 4090 chain's working set out of RAM. Written after prod_frozen_v3_heads
failed 2026-10-15 16:48:20 with `BadZipFile: Bad CRC-32 for file '2/al_q.npy'` while reading a teacher archive from the
copy; the copy's first verification ran right after rsync and may have read recently written pages from RAM. Read-only.
Exit 0: every file matches; 3: mismatches (listed in the report); 1: usage/IO failure."""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor


def check(job):
    root, rel, want_bytes, want_sha = job
    p = os.path.join(root, rel)
    try:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            h = hashlib.sha256(); n = 0
            while True:
                b = os.read(fd, 8 << 20)
                if not b: break
                h.update(b); n += len(b)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        d = h.hexdigest()
        return dict(file=rel, ok=(n == want_bytes and d == want_sha), bytes=n, sha256=d, want_bytes=want_bytes, want_sha256=want_sha, error=None)
    except OSError as e:
        return dict(file=rel, ok=False, bytes=-1, sha256='', want_bytes=want_bytes, want_sha256=want_sha, error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--report', required=True)
    ap.add_argument('--procs', type=int, default=3); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', default=None, help='text file of manifest-relative paths to check instead of every file')
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.root, 'manifest.json')))
    files = man['files']
    rels = [l.strip() for l in open(a.only) if l.strip()] if a.only else list(files)
    unknown = [r for r in rels if r not in files]
    if unknown: print('not in manifest:', unknown[:5]); return 1
    if a.limit: rels = rels[:a.limit]
    jobs = [(a.root, r, files[r]['bytes'], files[r]['sha256']) for r in rels]
    total = sum(j[2] for j in jobs); t0 = time.time(); done = 0; nbytes = 0; bad = []
    with ProcessPoolExecutor(a.procs) as ex:
        for r in ex.map(check, jobs, chunksize=8):
            done += 1; nbytes += max(r['bytes'], 0)
            if not r['ok']: bad.append(r); print('MISMATCH', json.dumps(r), flush=True)
            if done % 2000 == 0 or done == len(jobs):
                dt = time.time() - t0
                print(f'{done}/{len(jobs)} files, {nbytes / 2**30:.1f}/{total / 2**30:.1f} GiB, {nbytes / 2**20 / max(dt, 1e-9):.0f} MiB/s, {len(bad)} mismatch(es), {dt / 60:.1f} min', flush=True)
    rep = dict(status='clean' if not bad else 'mismatches', root=a.root, files_checked=done, bytes_checked=nbytes, mismatches=bad,
               seconds=time.time() - t0, page_cache='evicted before and after each file (posix_fadvise DONTNEED)', only=a.only, limit=a.limit,
               finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    json.dump(rep, open(a.report, 'w'), indent=1)
    print(f"{rep['status']}: {done} files, {len(bad)} mismatch(es), report {a.report}", flush=True)
    return 0 if not bad else 3


if __name__ == '__main__':
    sys.exit(main())

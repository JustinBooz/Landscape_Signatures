#!/usr/bin/env python3
"""One bounded, verified download of the existing production AIM checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import requests
import argparse
import concurrent.futures
import threading

REVISION = 'aca7431f88d64c554e3139eed7399ef0ad154d1d'
NAME = 'aim_7b_5bimgs_attnprobe_backbone.pth'
SHA256 = '184ed94cf9e0361977d64b6b9991d7cf6ef03b2f50905c3b933a6cf459045269'
SIZE = 25781707350
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_model_cache')
URL = f'https://huggingface.co/apple/AIM/resolve/{REVISION}/{NAME}'


def resume_ranges(recover_ssl=False):
    """One diagnosed resume; four disjoint ranges share one authoritative file."""
    dest = ROOT / NAME
    part = ROOT / (NAME + '.part')
    old_path = ROOT / (NAME + '.receipt.json')
    old = json.loads(old_path.read_text())
    prefix = old['prefix_bytes'] if recover_ssl else part.stat().st_size
    if dest.exists() or not 0 < prefix < SIZE:
        raise RuntimeError('Invalid existing checkpoint state')
    if recover_ssl:
        if (old.get('status') != 'failed' or old.get('error_type') != 'SSLError'
                or not old.get('range_resume') or old.get('ssl_recovery_used')
                or old.get('expected_sha256') != SHA256):
            raise RuntimeError('Only one recovery of the recorded TLS failure is allowed')
        saved_failure = ROOT / (NAME + '.failed_ranges_receipt.json')
        with saved_failure.open('x') as handle:
            json.dump(old, handle, indent=2)
            handle.write('\n')
    elif old.get('range_resume'):
        raise RuntimeError('Resume requires the stopped contiguous first attempt')
    if shutil.disk_usage(ROOT).free - (SIZE-prefix) < 40 * 2**30:
        raise RuntimeError('Insufficient disk headroom')
    start = old['started_unix'] if recover_ssl else time.time()
    ranges = []
    for i in range(4):
        lo = prefix + (SIZE-prefix)*i//4
        hi = prefix + (SIZE-prefix)*(i+1)//4 - 1
        ranges.append({'start': lo, 'end': hi, 'received_bytes': 0})
    state = dict(url=URL, revision=REVISION, expected_bytes=SIZE,
                 expected_sha256=SHA256, range_resume=True, prefix_bytes=prefix,
                 first_attempt=old, reason='Measured single-stream 11.3 MB/s would exceed original 20-minute ceiling.',
                 started_unix=start, wall_limit_s=2700, status='running', ranges=ranges)
    if recover_ssl:
        ranges = old['ranges']
        expected_start = prefix
        for r in ranges:
            if r['start'] != expected_start or not 0 <= r['received_bytes'] <= r['end']-r['start']+1:
                raise RuntimeError('Invalid saved range ledger')
            expected_start = r['end']+1
        if expected_start != SIZE or time.time()-start >= 2700:
            raise RuntimeError('Incomplete range coverage or original deadline exhausted')
        state = dict(old, status='running', ranges=ranges, ssl_recovery_used=True,
                     ssl_recovery_started_unix=time.time(),
                     previous_failure_receipt=str(saved_failure),
                     recovery_reason='First actual transfer failure: fresh TLS connections for missing ranges only; original 2700s deadline retained.')
        state.pop('error_type', None)
    lock = threading.Lock()
    stop = threading.Event()
    fd = os.open(part, os.O_RDWR)

    def save():
        with lock:
            state['elapsed_s'] = time.time()-start
            state['received_bytes'] = prefix + sum(r['received_bytes'] for r in ranges)
            tmp = old_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, indent=2)+'\n')
            os.replace(tmp, old_path)

    def fetch(r):
        lo, hi = r['start']+r['received_bytes'], r['end']
        if lo == hi+1:
            return
        with requests.get(URL, headers={'Range': f'bytes={lo}-{hi}'},
                          stream=True, timeout=(20,40)) as response:
            if response.status_code != 206 or response.headers.get('content-range') != f'bytes {lo}-{hi}/{SIZE}':
                raise RuntimeError('Server did not honor the exact nonoverlapping range')
            pos, last = lo, time.time()
            for chunk in response.iter_content(4*2**20):
                if stop.is_set() or time.time()-start > 2700:
                    raise RuntimeError('Range deadline or sibling failure')
                if pos+len(chunk) > hi+1:
                    raise RuntimeError('Range byte budget exceeded')
                view = memoryview(chunk)
                while view:
                    written = os.pwrite(fd, view, pos)
                    if written <= 0: raise RuntimeError('Short disk write')
                    pos += written
                    view = view[written:]
                r['received_bytes'] = pos-r['start']
                if time.time()-last > 20:
                    save(); last=time.time()
            if pos != hi+1: raise RuntimeError('Incomplete range')
        r['complete'] = True
        save()

    save()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch,r) for r in ranges]
            for future in concurrent.futures.as_completed(futures):
                try: future.result()
                except BaseException:
                    stop.set()
                    raise
        os.fsync(fd)
        os.close(fd); fd=None
        digest = hashlib.sha256()
        with part.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8*2**20), b''): digest.update(chunk)
        if part.stat().st_size != SIZE or digest.hexdigest() != SHA256:
            raise RuntimeError('Checkpoint content verification failed')
        os.replace(part,dest)
        state.update(status='complete', path=str(dest), sha256=digest.hexdigest())
    except BaseException as exc:
        stop.set()
        state.update(status='failed', error_type=type(exc).__name__)
        save()
        raise RuntimeError(state['error_type']) from None
    finally:
        if fd is not None: os.close(fd)
    save()
    print(json.dumps({'status':state['status'],'path':str(dest),'elapsed_s':state['elapsed_s'],'sha256':state['sha256']}))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / NAME
    part = ROOT / (NAME + '.part')
    if dest.exists() or part.exists():
        raise RuntimeError('Existing checkpoint/partial: inspect it; do not duplicate or overwrite.')
    if shutil.disk_usage(ROOT).free - SIZE < 40 * 2**30:
        raise RuntimeError('Insufficient admitted disk headroom')
    start = time.time()
    state = {'url': URL, 'revision': REVISION, 'expected_bytes': SIZE,
             'expected_sha256': SHA256, 'started_unix': start,
             'wall_limit_s': 1200, 'attempt': 1, 'status': 'running'}

    def save():
        tmp = ROOT / (NAME + '.receipt.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        os.replace(tmp, ROOT / (NAME + '.receipt.json'))

    save()
    received = 0
    digest = hashlib.sha256()
    last = start
    try:
        with requests.get(URL, stream=True, timeout=(20, 40)) as response:
            response.raise_for_status()
            if int(response.headers.get('content-length', SIZE)) != SIZE:
                raise RuntimeError('Checkpoint length mismatch')
            with part.open('xb') as handle:
                for chunk in response.iter_content(8 * 2**20):
                    if time.time() - start > 1200:
                        raise RuntimeError('Wall budget exhausted')
                    received += len(chunk)
                    if received > SIZE:
                        raise RuntimeError('Byte budget exhausted')
                    digest.update(chunk)
                    handle.write(chunk)
                    if time.time() - last >= 20:
                        state.update(received_bytes=received, elapsed_s=time.time()-start)
                        save()
                        last = time.time()
                handle.flush()
                os.fsync(handle.fileno())
        if received != SIZE or digest.hexdigest() != SHA256:
            raise RuntimeError('Checkpoint content verification failed')
        os.replace(part, dest)
        state.update(status='complete', path=str(dest), received_bytes=received,
                     sha256=digest.hexdigest(), elapsed_s=time.time()-start)
    except Exception as exc:
        # Do not log redirect URLs, response bodies or request credentials.
        state.update(status='failed', error_type=type(exc).__name__,
                     received_bytes=received, elapsed_s=time.time()-start)
        save()
        raise RuntimeError(state['error_type']) from None
    save()
    print(json.dumps(state))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-ranges', action='store_true')
    parser.add_argument('--recover-ssl-ranges', action='store_true')
    args = parser.parse_args()
    if args.resume_ranges and args.recover_ssl_ranges:
        parser.error('Choose one resume operation')
    resume_ranges(recover_ssl=args.recover_ssl_ranges) if args.resume_ranges or args.recover_ssl_ranges else main()

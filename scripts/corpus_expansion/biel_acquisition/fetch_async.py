#!/usr/bin/env python3
"""Asynchronous pixel fetch for the panorama sources of the Biel ledger (user 2026-09-30: "we had it going very quickly
before"). Same status files and tar shards as fetch.py, the concurrency of the v1 ingestion / reproject pass:
  apple   N panoramas in flight, six faces each through a thread pool under a face semaphore (streetlevel lookaround)
  google  resolve at the ledger coordinates and match the id among current + historical (by-id alone is unreliable,
          reproject_fix C0), refetch full metadata for a historical match, equirect through a tile-paced session
  bing    find_panorama_by_id_async -> get_panorama_async (cubemap stitched by streetlevel)
Rates are ceilings with AIMD backoff (a 429 / 5xx halves the rate once per episode; clean runs recover). Resumable: rows
already downloaded / unavailable are never re-requested; failed rows are retried up to --max-retries.
Usage: fetch_async.py --source apple|google|bing [--workers 24] [--rps 20] [--tile-rps 128] [--zoom Z] [--limit N]
"""
import argparse, asyncio, functools, hashlib, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import signal
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); import fetch as F
LEDGER_DIR = F.LEDGER_DIR


def log(m): print(f'[biel-afetch {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def heic_to_jpeg(b, quality=95):
    """Apple serves HEIC faces; the v1 scraper stored JPEG members. Decoded once, re-encoded at quality 95 (recorded deviation: the
    v1 encoder's quality is not on record)."""
    import pillow_heif; from PIL import Image
    pillow_heif.register_heif_opener(); im = Image.open(io.BytesIO(b)).convert('RGB'); buf = io.BytesIO(); im.save(buf, format='JPEG', quality=quality); return buf.getvalue()


class Throttle:
    """Global min-inter-request spacing with AIMD backoff (reproject_fix lineage): the configured rps is a ceiling."""
    def __init__(self, rps, name=''):
        self.max_rate = max(rps, 0.01); self.rate = self.max_rate; self.name = name; self._next = 0.0; self._lock = asyncio.Lock(); self._ok_run = 0; self._last_penalty = -1e9
    async def wait(self):
        async with self._lock:
            now = time.monotonic(); delay = self._next - now; self._next = max(now, self._next) + 1.0 / self.rate
        if delay > 0: await asyncio.sleep(delay)
    def penalize(self, why=''):
        now = time.monotonic()
        if now - self._last_penalty < 30: return
        self._last_penalty = now; self.rate = max(self.rate / 2, self.max_rate * 0.05); self._ok_run = 0; log(f'{self.name}: {why}: rate halved to {self.rate:.2f}/s')
    def ok(self):
        self._ok_run += 1
        if self._ok_run >= 50 and self.rate < self.max_rate: self.rate = min(self.max_rate, self.rate * 1.1); self._ok_run = 0


class ThrottledSession:
    """aiohttp session proxy pacing every .get() (streetlevel's downloaders only use session.get)."""
    def __init__(self, session, throttle): self._s, self._t = session, throttle
    def get(self, url, **kw): return _CM(self._s, self._t, url, kw)
    def __getattr__(self, n): return getattr(self._s, n)


class _CM:
    def __init__(self, s, t, url, kw): self.s, self.t, self.url, self.kw = s, t, url, kw
    async def __aenter__(self): await self.t.wait(); self.cm = self.s.get(self.url, **self.kw); r = await self.cm.__aenter__(); (self.t.penalize(f'http {r.status}') if r.status == 429 or r.status >= 500 else self.t.ok()); return r
    async def __aexit__(self, *a): return await self.cm.__aexit__(*a)


def load_status_merged(source):
    """Ledger candidates of a source merged with every status file written for it (fetch.py shards included)."""
    df = pd.read_parquet(LEDGER_DIR / 'ledger.parquet'); d = df[(df.source == source) & (df.status != 'held')].drop_duplicates('source_id', keep='first').copy()
    for c in ('sha256', 'bytes', 'shard', 'member'): d[c] = None
    d = d.set_index('source_id')
    for st in sorted(LEDGER_DIR.glob(f'fetch_status_{source}.parquet')):   # only this source's own status file (sharded fetch.py files were pre-parity dumps; a stale 'downloaded' there overrode parity receipts, 2026-09-30 19:10)
        s = pd.read_parquet(st).drop_duplicates('source_id', keep='last').set_index('source_id'); s = s[s.status != 'candidate']
        cols = [c for c in ('status', 'retries', 'last_error', 'sha256', 'bytes', 'shard', 'member') if c in s.columns]; d.update(s[cols])
    return d.reset_index()


def reconcile(source, d):
    """Receipts are not artifacts (2026-09-27 lesson): a row recorded 'downloaded' whose shard tar AND shard manifest are both
    absent from this source's staging directory (e.g. the pre-parity raw dumps under apple.s*of4/, or a shard lost to a kill
    before its atomic close) is reset to 'candidate'. A shard deleted by the streaming pipeline keeps its manifest, so its
    rows stay downloaded."""
    if 'shard' not in d: return d
    dl = d.status == 'downloaded'
    if not dl.any(): return d
    pix = F.stage_dir(source); have = {q.name for q in pix.glob('*.tar')} | {q.name.replace('.manifest.json', '.tar') for q in pix.glob('*.manifest.json')}
    gone = dl & ~d.shard.astype(str).isin(have)
    if gone.any(): d.loc[gone, ['status', 'shard', 'member', 'sha256', 'bytes']] = ['candidate', None, None, None, None]; log(f'{source}: {int(gone.sum())} downloaded receipts without a staged shard or manifest reset to candidate ({int(dl.sum() - gone.sum())} kept)')
    # the other direction: a staged manifest is the artifact of record; a row it lists that is not 'downloaded' (a receipt lost
    # to a kill or overwritten by a stale status file, 2026-09-30 19:10) is restored from the manifest
    staged = {}
    for mp in sorted(pix.glob('*.manifest.json')):
        try:
            for e in json.loads(mp.read_text()): staged.setdefault(str(e.get('source_id')), mp.name.replace('.manifest.json', '.tar'))
        except Exception as ex: log(f'{source}: unreadable manifest {mp.name}: {ex}')
    idx = (d['source_id'] if 'source_id' in d.columns else d.index.to_series()).astype(str).to_numpy(); lost = ((d.status != 'downloaded') & pd.Series(idx, index=d.index).isin(staged)).to_numpy()
    if lost.any():
        d.loc[lost, 'status'] = 'downloaded'; d.loc[lost, 'shard'] = [staged[i] for i in idx[lost]]; d.loc[lost, 'retries'] = 0; log(f'{source}: {int(lost.sum())} rows restored to downloaded from staged manifests')
    return d


def save_status(source, d): F.save_status(source, d)


async def run(source, a):
    import aiohttp
    from streetlevel import lookaround, streetview, streetside
    d = reconcile(source, load_status_merged(source)); todo = d[(d.status == 'candidate') | ((d.status == 'failed') & (pd.to_numeric(d.retries, errors='coerce').fillna(0) < a.max_retries))]
    if a.limit: todo = todo.head(a.limit)
    log(f'{source}: {len(d)} rows; status {d.status.value_counts().to_dict()}; to do {len(todo)}')
    writer = F.ShardWriter(source); wlock = asyncio.Lock(); tpool = ThreadPoolExecutor(max_workers=a.workers * 2); ppool = ProcessPoolExecutor(max_workers=a.decode_procs); loop = asyncio.get_event_loop(); stopped = {'sig': None}
    thr = Throttle(a.rps, f'{source}/pano'); tile_thr = Throttle(a.tile_rps, f'{source}/tile'); face_sem = asyncio.Semaphore(a.workers * 4); auth = lookaround.Authenticator() if source == 'apple' else None
    counts = dict(ok=0, un=0, fail=0); t0 = time.time(); consecutive_fail = 0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'}) as session:
        tsession = ThrottledSession(session, tile_thr)

        async def one(i, r):
            nonlocal consecutive_fail
            try:
                await thr.wait()
                if source == 'apple':
                    # corpus parity (DECISIONS 2026-09-30): full-resolution faces (zoom 0), stored as the v1 sample layout the
                    # reprojection pass reads: members '{sample_key}.img1.jpg' / '{sample_key}.img2.jpg' (JPEG; Apple serves HEIC,
                    # the v1 scraper converted), sample_key = 'unified_{pano}_{suffix}', suffix face0_face2 / face1_face3
                    pid, bid = [int(x) for x in str(r.source_id).split('_')]
                    async def face(fid):
                        async with face_sem: return await loop.run_in_executor(tpool, functools.partial(lookaround.get_panorama_face, (pid, bid), fid, a.zoom, auth))
                    heic = await asyncio.gather(*[face(f) for f in range(4)]); thr.ok()
                    jpegs = await asyncio.gather(*[loop.run_in_executor(ppool, heic_to_jpeg, h) for h in heic])   # CPU-bound decode+encode in processes (threads ran at 0.7 panoramas/s on two cores)
                    async with wlock:
                        shard = None
                        for suffix, (fa, fb) in (('face0_face2', (0, 2)), ('face1_face3', (1, 3))):
                            sk = f'unified_{pid}_{suffix}'
                            for tag, fid in (('img1', fa), ('img2', fb)): shard, _ = writer.add(f'{sk}.{tag}.jpg', jpegs[fid], dict(source_id=str(r.source_id), sample_key=sk, tag=tag, face=fid, sha256=hashlib.sha256(jpegs[fid]).hexdigest(), captured_at=str(r.captured_at), heading=float(r.compass) if pd.notna(r.compass) else None, lat=float(r.lat), lon=float(r.lon), lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n), zoom=a.zoom))
                    sha = hashlib.sha256(b''.join(jpegs)).hexdigest(); size = sum(len(x) for x in jpegs); member = f'unified_{pid}_face*.img*.jpg'
                elif source == 'google':
                    p = await streetview.find_panorama_async(r.lat, r.lon, session, radius=25)
                    if p is None: raise LookupError('no panorama at the ledger coordinates')
                    cands = [c for c in ([p] + list(getattr(p, 'historical', None) or [])) if c is not None]; pano = next((c for c in cands if str(c.id) == str(r.source_id)), None)
                    if pano is None: raise LookupError('id not among current + historical at these coordinates')
                    if getattr(pano, 'image_sizes', None) is None:
                        full = await streetview.find_panorama_by_id_async(str(pano.id), session)
                        if full is None or getattr(full, 'image_sizes', None) is None: raise LookupError('historical entry without full metadata')
                        pano = full
                    im = await streetview.get_panorama_async(pano, tsession, zoom=min(a.zoom, len(pano.image_sizes) - 1)); thr.ok()
                    if im.width != 2 * im.height: raise LookupError('bad panorama aspect')
                    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=92); data = buf.getvalue(); sha = hashlib.sha256(data).hexdigest(); size = len(data)
                    async with wlock: shard, member = writer.add(f'google_{r.source_id}.jpg', data, dict(source_id=str(r.source_id), sha256=sha, captured_at=str(getattr(pano, 'date', None)), heading=float(getattr(pano, 'heading', 0) or 0), lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n), zoom=a.zoom))
                else:
                    pano = await streetside.find_panorama_by_id_async(int(r.source_id), session)
                    if pano is None: raise LookupError('no panorama for id')
                    im = await streetside.get_panorama_async(pano, tsession, zoom=min(a.zoom, pano.max_zoom)); thr.ok()
                    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=92); data = buf.getvalue(); sha = hashlib.sha256(data).hexdigest(); size = len(data)
                    async with wlock: shard, member = writer.add(f'bing_{r.source_id}.jpg', data, dict(source_id=str(r.source_id), sha256=sha, captured_at=str(getattr(pano, 'date', None)), heading=float(getattr(pano, 'heading', 0) or 0), lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n), zoom=a.zoom))
                d.loc[i, ['status', 'sha256', 'bytes', 'shard', 'member', 'last_error']] = ['downloaded', sha, size, shard, member, '']; counts['ok'] += 1; consecutive_fail = 0
            except LookupError as ex:
                d.loc[i, ['status', 'last_error']] = ['unavailable', str(ex)[:160]]; counts['un'] += 1; consecutive_fail = 0
            except Exception as ex:
                msg = f'{type(ex).__name__}: {str(ex)[:140]}'; d.loc[i, ['status', 'retries', 'last_error']] = ['failed', int(pd.to_numeric(r.retries, errors='coerce') or 0) + 1, msg]; counts['fail'] += 1; consecutive_fail += 1
                if '429' in msg or 'Too Many' in msg: thr.penalize(msg[:40])
            n = counts['ok'] + counts['un'] + counts['fail']
            if n % 200 == 0:
                save_status(source, d); log(f'{source}: {counts["ok"]} downloaded, {counts["un"]} unavailable, {counts["fail"]} failed, {n / (time.time() - t0):.1f}/s, rate ceiling {thr.rate:.1f}/s')
            if consecutive_fail > 60: raise RuntimeError('circuit breaker: >60 consecutive failures (rate-limit episode?); worklist preserved')

        sem = asyncio.Semaphore(a.workers); tasks = []
        async def guarded(i, r):
            async with sem: await one(i, r)
        def on_signal(signum):
            stopped['sig'] = signum; log(f'{source}: signal {signum}: cancelling in-flight rows, closing the open shard, saving status')
            for t in tasks: t.cancel()
        for sg in (signal.SIGTERM, signal.SIGINT): loop.add_signal_handler(sg, functools.partial(on_signal, sg))
        try:
            for i, r in todo.iterrows(): tasks.append(asyncio.create_task(guarded(i, r)))
            for t in asyncio.as_completed(tasks):
                try: await t
                except asyncio.CancelledError:
                    if stopped['sig'] is None: raise
        finally:
            for t in tasks: t.cancel()
            writer.close(); save_status(source, d); ppool.shutdown(wait=False, cancel_futures=True)
    rec = dict(source=source, downloaded=counts['ok'], unavailable=counts['un'], failed=counts['fail'], status=d.status.value_counts().to_dict(), bytes=int(pd.to_numeric(d.bytes, errors='coerce').fillna(0).sum()), seconds=time.time() - t0, workers=a.workers, rps_ceiling=a.rps, tile_rps_ceiling=a.tile_rps, zoom=a.zoom, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (LEDGER_DIR / f'fetch_receipt_{source}_async.json').write_text(json.dumps(rec, indent=1)); log(json.dumps(rec))
    if stopped['sig'] is not None: sys.exit(130)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True, choices=['apple', 'google', 'bing']); ap.add_argument('--workers', type=int, default=24); ap.add_argument('--rps', type=float, default=20.0); ap.add_argument('--tile-rps', type=float, default=128.0)
    ap.add_argument('--zoom', type=int, default=None); ap.add_argument('--decode-procs', type=int, default=12); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--max-retries', type=int, default=3); a = ap.parse_args()
    if a.zoom is None: a.zoom = {'apple': 0, 'google': 3, 'bing': 2}[a.source]   # apple: full-resolution faces, as the corpus
    asyncio.run(run(a.source, a))


if __name__ == '__main__': main()

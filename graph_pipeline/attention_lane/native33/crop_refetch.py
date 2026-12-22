"""Verified refetch of uncached Mapillary expansion frames for the crop cache: the corpus stored `thumb_1024` VERBATIM (crop_version
0), so the same bytes come from the Graph API; each downloaded frame is decoded with the extractor's own decode and accepted
ONLY when its pixel sha256 equals the city store's pixel_sha256 for that row (identity), otherwise recorded as unverified and
left to the tar path. Written into the cache with the worker tag 'r' (shard names never collide with the scanners').
"""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, httpx
REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane/native33')); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion'))
from crop_cache import OUT, matched_rows, cached_index, Writer, log as _log
import extract_vitl_patch_stream as X
def log(m): print(f'[crop-refetch {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def token():
    for line in (REPO / '.env').read_text().splitlines():
        if line.startswith('MAPILLARY_TOKEN='): return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise SystemExit('no MAPILLARY_TOKEN')


def store_pixel_sha():
    from extract_native33 import store_geometry_map
    return {g: v[2] for g, v in store_geometry_map().items()}


import threading
_lock = threading.Lock(); _next = [0.0]; DL_RPS = 40.0
def _pace():
    """Global pacing of the CDN downloads (the expansion scraper ran the fbcdn downloads at <= 100 req/s; 40 here)."""
    with _lock:
        now = time.time(); t = max(now, _next[0]); _next[0] = t + 1.0 / DL_RPS
    if t > now: time.sleep(t - now)


def thumb_urls(client, tok, ids, batch=50):
    """Batched Graph API lookups (the certified scraper's pattern: <= 50 ids per request, ~20 req/s ceiling); single-id lookups
    hung for a minute each on 2026-10-01 00:20. Returns id -> thumb_1024_url (missing ids absent)."""
    out = {}
    for s in range(0, len(ids), batch):
        chunk = ids[s:s + batch]
        for attempt in range(5):
            try:
                r = client.get('https://graph.mapillary.com/images', params=dict(image_ids=','.join(chunk), fields='id,thumb_1024_url', access_token=tok), timeout=60)
                if r.status_code == 429: time.sleep(5 * (attempt + 1)); continue
                if r.status_code != 200: log(f'graph batch {s // batch}: HTTP {r.status_code}'); break
                for d in r.json().get('data', []):
                    if d.get('thumb_1024_url'): out[str(d['id'])] = d['thumb_1024_url']
                break
            except Exception as ex: log(f'graph batch {s // batch}: {type(ex).__name__}'); time.sleep(2 ** attempt)
        time.sleep(0.06)
    return out


def download(client, url):
    err = ''
    for attempt in range(3):
        try:
            _pace(); d = client.get(url, timeout=120, follow_redirects=True)
            if d.status_code == 200: return d.content, ''
            err = f'download {d.status_code}'
        except Exception as ex: err = f'{type(ex).__name__}: {str(ex)[:80]}'
        time.sleep(2 ** attempt)
    return None, err


def main():
    rows = matched_rows('biel'); have = set(cached_index().global_index.astype(int)); todo = rows[~rows.global_index.isin(have) & (rows.source == 'mapillary_expansion')].reset_index(drop=True)
    sha = store_pixel_sha(); tok = token(); log(f'{len(todo)} uncached expansion rows; store shas {len(sha)}')
    w = Writer(tag='r'); ok = bad = 0; unverified = []; t0 = time.time()
    with httpx.Client(headers={'User-Agent': 'landscape-signatures/biel-crop-refetch'}) as client, ThreadPoolExecutor(8) as ex:
        urls = thumb_urls(client, tok, [str(x) for x in todo.sample_key]); log(f'thumb urls for {len(urls)} of {len(todo)} ids ({time.time() - t0:.0f}s)')
        def job(r): 
            u = urls.get(str(r.sample_key))
            if u is None: return r, None, 'no thumb_1024_url'
            b, err = download(client, u); return r, b, err
        for k, (r, b, err) in enumerate(ex.map(job, [r for r in todo.itertuples()])):
            if b is None: unverified.append((int(r.global_index), err)); bad += 1; continue
            _, chw = X._decode((0, b))
            if chw is None or hashlib.sha256(chw.tobytes()).hexdigest() != sha.get(int(r.global_index)): unverified.append((int(r.global_index), 'pixel sha mismatch' if chw is not None else 'undecodable')); bad += 1; continue
            w.add(X.member_name(r.sample_key, r.image_type), b, dict(global_index=int(r.global_index), image_uid=str(r.image_uid), sample_key=str(r.sample_key), image_type=str(r.image_type), source=str(r.source), source_stem=str(r.stem), source_tar='mapillary graph api thumb_1024 (verified by pixel sha against the city store)', jpeg_sha256=hashlib.sha256(b).hexdigest())); ok += 1
            if (k + 1) % 200 == 0: log(f'{k + 1}/{len(todo)}: verified {ok}, unverified {bad} {pd.Series([e for _, e in unverified]).value_counts().head(3).to_dict() if unverified else {}}, {(k + 1) / (time.time() - t0):.1f}/s')
    w.close(); idx = cached_index(); rec = dict(city='biel', matched_rows=int(len(rows)), cached_rows=int(idx.global_index.nunique()), refetched_verified=ok, refetch_unverified=len(unverified), unverified_reasons=pd.Series([e for _, e in unverified]).value_counts().to_dict() if unverified else {}, shards=int(idx.cache_shard.nunique()), seconds=round(time.time() - t0, 1), written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (OUT / 'crop_refetch_receipt.json').write_text(json.dumps(dict(rec, unverified=unverified[:2000]), indent=1))
    if rec['cached_rows'] == rec['matched_rows']: (OUT / 'crop_cache_receipt_biel.json').write_text(json.dumps(rec, indent=1))
    log(json.dumps({k: v for k, v in rec.items()})); return 0 if rec['cached_rows'] == rec['matched_rows'] else 2


if __name__ == '__main__': sys.exit(main())

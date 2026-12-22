#!/usr/bin/env python3
"""Pixel fetch for the Biel acquisition ledger (stage after ledger.py consolidate). Downloads candidate rows per source into
tar shards of 2,000 images under the acquisition generation on Data_1 (exFAT: few large files, never a directory of small
ones), writes a per-shard manifest, and records per row: downloaded (sha256, bytes, shard, member), unavailable (HTTP 404 /
410 / deleted), failed (retry count, last error), excluded (never fetched: held rows, non-image mime). Resumable: a row
whose status is downloaded / unavailable / excluded is never re-requested; failed rows are retried up to --max-retries.
Usage: fetch.py --source mapillary|panoramax|flickr|commons|gbif|apple|google|bing [--limit N] [--licences cc-only|all]
Sources through the streetlevel library (apple / google / bing) fetch panorama faces or equirectangular images at a fixed
zoom; their terms caveats are recorded in sources.json and are the user's decision, not this script's.
"""
import argparse, hashlib, io, json, os, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path('/home/jubooz/landscape_signatures'); LEDGER_DIR = REPO / 'v2_data/biel_acquisition_20260930'
PIX = Path('/media/jubooz/Data_1/biel_acquisition_20260930'); SHARD_ROWS = 2000
USER_AGENT = 'landscape-signatures-biel-acquisition/1.0 (research; contact via repository)'


def log(m): print(f'[biel-fetch {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def load_ledger(source):
    df = pd.read_parquet(LEDGER_DIR / 'ledger.parquet'); st = LEDGER_DIR / f'fetch_status_{source}.parquet'
    d = df[(df.source == source) & (df.status != 'held')].drop_duplicates('source_id', keep='first').copy()   # fetch candidates only; one row per provider id (held rows carry several crops per panorama)
    if st.exists():
        s = pd.read_parquet(st).drop_duplicates('source_id', keep='last').set_index('source_id'); d = d.set_index('source_id'); d.update(s[['status', 'retries', 'last_error']]); d = d.reset_index()
        for c in ('sha256', 'bytes', 'shard', 'member'):
            d[c] = d.source_id.map(s[c]) if c in s.columns else None
    else:
        for c in ('sha256', 'bytes', 'shard', 'member'): d[c] = None
    return d


def save_status(source, d):
    tmp = LEDGER_DIR / f'fetch_status_{source}.parquet.tmp'; d[['source_id', 'status', 'retries', 'last_error', 'sha256', 'bytes', 'shard', 'member']].to_parquet(tmp); os.replace(tmp, LEDGER_DIR / f'fetch_status_{source}.parquet')


class ShardWriter:
    """Appends members to tar shards of SHARD_ROWS rows; a manifest per shard; atomic close (tmp + rename)."""
    def __init__(self, source):
        self.dir = stage_dir(source); self.dir.mkdir(parents=True, exist_ok=True); self.source = source
        # next index = 1 + the highest index among existing tars AND manifests (a streamed shard deleted after reprojection keeps its
        # manifest; a count of tars would reuse its name and overwrite that manifest)
        import re; idx = [int(m.group(1)) for q in list(self.dir.glob(f'biel-{source}-*.tar')) + list(self.dir.glob(f'biel-{source}-*.manifest.json')) + list(self.dir.glob(f'{source}-*.tar')) for m in [re.search(r'-(\d{6})\.(tar|manifest\.json)$', q.name)] if m]
        self.k = (max(idx) + 1) if idx else 0; self.tar = None; self.n = 0; self.manifest = []
    def _open(self):
        self.path = self.dir / f'biel-{self.source}-{self.k:06d}.tar'; self.tmp = self.path.with_suffix('.tar.tmp'); self.tar = tarfile.open(self.tmp, 'w'); self.n = 0; self.manifest = []
    def add(self, member, data, meta):
        if self.tar is None: self._open()
        ti = tarfile.TarInfo(member); ti.size = len(data); ti.mtime = int(time.time()); self.tar.addfile(ti, io.BytesIO(data)); self.manifest.append(dict(member=member, bytes=len(data), **meta)); self.n += 1
        shard = self.path.name
        if self.n >= SHARD_ROWS: self.close()
        return shard, member
    def close(self):
        if self.tar is None: return
        self.tar.close(); (self.tmp.with_suffix('.manifest.json')).write_text(json.dumps(self.manifest)); os.replace(self.tmp, self.path); os.replace(self.tmp.with_suffix('.manifest.json'), self.path.with_suffix('.manifest.json')); self.k += 1; self.tar = None


def stage_dir(source):
    """Staging directory of a source's raw downloads. Apple faces (13 MB per panorama, streamed) go to an SSD when
    BIEL_APPLE_STAGING is set (2026-09-30 20:25: staging on the spinning Data_1 saturated it); exFAT drives cannot hold symlinks,
    so the path is a setting, not a link."""
    if source == 'apple' and os.environ.get('BIEL_APPLE_STAGING'): return Path(os.environ['BIEL_APPLE_STAGING'])
    return PIX / source


def http_get(client, url, tries=4):
    import httpx
    for attempt in range(tries):
        try:
            r = client.get(url, follow_redirects=True)
            if r.status_code == 200: return r.content, None
            if r.status_code in (404, 410, 403): return None, f'http {r.status_code}'
            if r.status_code == 429: time.sleep(10 * (attempt + 1)); continue
            time.sleep(2 ** attempt)
        except httpx.HTTPError as ex: err = str(ex)[:120]; time.sleep(2 ** attempt)
    return None, 'retries exhausted'


def fetch_url_source(source, d, client, writer, limit, licences):
    """Sources with a direct image URL in the ledger: mapillary (thumb_1024 via Graph API lookup when the url is empty),
    panoramax (geovisio:image), flickr (url_o / url_l), commons (img_url), gbif (media_url)."""
    todo = d[(d.status == 'candidate') | ((d.status == 'failed') & (d.retries < 3))]
    if licences == 'cc-only' and source == 'flickr': todo = todo[~todo.license.astype(str).str.contains('All-Rights', na=False)]
    if limit: todo = todo.head(limit)
    token = None
    if source == 'mapillary':
        for line in (REPO / '.env').read_text().splitlines():
            if line.startswith('MAPILLARY_TOKEN='): token = line.split('=', 1)[1].strip()
    n_ok = n_un = n_fail = 0
    for i, r in todo.iterrows():
        url = r.url
        if source == 'mapillary' and not url:
            body, err = http_get(client, f'https://graph.mapillary.com/{r.source_id}?fields=thumb_1024_url&access_token={token}')
            if body: url = json.loads(body).get('thumb_1024_url')
            if not url: d.loc[i, ['status', 'last_error']] = ['unavailable', err or 'no thumb url']; n_un += 1; continue
        if not url: d.loc[i, ['status', 'last_error']] = ['unavailable', 'no url']; n_un += 1; continue
        data, err = http_get(client, url)
        if data is None:
            if err and err.startswith('http'): d.loc[i, ['status', 'last_error']] = ['unavailable', err]; n_un += 1
            else: d.loc[i, ['status', 'retries', 'last_error']] = ['failed', int(r.retries or 0) + 1, err]; n_fail += 1
            continue
        if not (data[:3] == b'\xff\xd8\xff' or data[:8] == b'\x89PNG\r\n\x1a\n'): d.loc[i, ['status', 'last_error']] = ['excluded', 'not a jpeg/png']; n_un += 1; continue
        sha = hashlib.sha256(data).hexdigest(); ext = 'jpg' if data[:3] == b'\xff\xd8\xff' else 'png'; member = f'{source}_{r.source_id}.{ext}'
        shard, member = writer.add(member, data, dict(source_id=str(r.source_id), sha256=sha, url=url, license=str(r.license), captured_at=str(r.captured_at), lv95_e=float(r.lv95_e) if pd.notna(r.lv95_e) else None, lv95_n=float(r.lv95_n) if pd.notna(r.lv95_n) else None))
        d.loc[i, ['status', 'sha256', 'bytes', 'shard', 'member', 'last_error']] = ['downloaded', sha, len(data), shard, member, '']; n_ok += 1
        if (n_ok + n_un + n_fail) % 200 == 0: save_status(writer.source, d); log(f'{writer.source}: {n_ok} downloaded, {n_un} unavailable/excluded, {n_fail} failed')
        time.sleep(0.05)
    return n_ok, n_un, n_fail


def fetch_streetlevel(source, d, writer, limit, zoom):
    """apple: every face of the panorama at `zoom` (lookaround.get_panorama_face with an Authenticator); google: the
    equirectangular panorama at `zoom` (streetview.get_panorama); bing: the stitched cubemap (streetside.get_panorama)."""
    from streetlevel import lookaround, streetview, streetside
    todo = d[(d.status == 'candidate') | ((d.status == 'failed') & (d.retries < 3))]
    if limit: todo = todo.head(limit)
    auth = lookaround.Authenticator() if source == 'apple' else None; n_ok = n_un = n_fail = 0
    import requests; gsession = requests.Session(); gsession.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'})
    for i, r in todo.iterrows():
        try:
            if source == 'apple':
                pid, bid = [int(x) for x in str(r.source_id).split('_')]; datas = []
                for face in range(6):
                    datas.append(lookaround.get_panorama_face((pid, bid), face, zoom, auth))
                sha = hashlib.sha256(b''.join(datas)).hexdigest(); shard = None
                for face, data in enumerate(datas): shard, member = writer.add(f'apple_{r.source_id}_face{face}.heic', data, dict(source_id=str(r.source_id), face=face, sha256=hashlib.sha256(data).hexdigest(), captured_at=str(r.captured_at), heading=float(r.compass) if pd.notna(r.compass) else None, lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n)))
                size = sum(len(x) for x in datas); member = f'apple_{r.source_id}_face*.heic'
            elif source == 'google':
                pano = streetview.find_panorama_by_id(str(r.source_id), session=gsession)   # the metadata endpoint answers None both for missing ids and under rate limiting: one attempt per pass, the row stays retryable ('failed'), never 'unavailable' from a None
                if pano is None: raise RuntimeError('metadata lookup returned nothing (retry in a later pass)')
                im = streetview.get_panorama(pano, zoom=zoom); buf = io.BytesIO(); im.save(buf, format='JPEG', quality=92); data = buf.getvalue(); sha = hashlib.sha256(data).hexdigest()
                shard, member = writer.add(f'google_{r.source_id}.jpg', data, dict(source_id=str(r.source_id), sha256=sha, captured_at=str(getattr(pano, 'date', None)), heading=float(getattr(pano, 'heading', 0) or 0), lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n), zoom=zoom)); size = len(data)
            else:
                pano = streetside.find_panorama_by_id(int(r.source_id)); im = streetside.get_panorama(pano, zoom=min(zoom, pano.max_zoom)); buf = io.BytesIO(); im.save(buf, format='JPEG', quality=92); data = buf.getvalue(); sha = hashlib.sha256(data).hexdigest()
                shard, member = writer.add(f'bing_{r.source_id}.jpg', data, dict(source_id=str(r.source_id), sha256=sha, captured_at=str(getattr(pano, 'date', None)), heading=float(getattr(pano, 'heading', 0) or 0), lv95_e=float(r.lv95_e), lv95_n=float(r.lv95_n), zoom=zoom)); size = len(data)
            d.loc[i, ['status', 'sha256', 'bytes', 'shard', 'member', 'last_error']] = ['downloaded', sha, size, shard, member, '']; n_ok += 1
        except Exception as ex:
            msg = str(ex)[:160]
            if any(k in msg.lower() for k in ('404', 'not found', 'no panorama for id after')): d.loc[i, ['status', 'last_error']] = ['unavailable', msg]; n_un += 1
            else: d.loc[i, ['status', 'retries', 'last_error']] = ['failed', int(r.retries or 0) + 1, msg]; n_fail += 1
        if (n_ok + n_un + n_fail) % 100 == 0: save_status(writer.source, d); log(f'{writer.source}: {n_ok} downloaded, {n_un} unavailable, {n_fail} failed')
        time.sleep(1.5 if source == 'google' else 0.1)
    return n_ok, n_un, n_fail


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--licences', default='all', choices=['all', 'cc-only']); ap.add_argument('--zoom', type=int, default=2); ap.add_argument('--shard', default=None, help='k/N: this worker fetches ledger rows with hash(source_id) mod N == k; status files and tars are per shard')
    a = ap.parse_args()
    d = load_ledger(a.source); tag = a.source
    if a.shard:
        k, N = [int(x) for x in a.shard.split('/')]; keep = np.array([int(hashlib.sha1(str(i).encode()).hexdigest(), 16) % N == k for i in d.source_id]); d = d[keep].copy(); tag = f'{a.source}.s{k}of{N}'
    log(f'{tag}: {len(d)} ledger rows; status {d.status.value_counts().to_dict()}')
    writer = ShardWriter(tag); t0 = time.time()
    try:
        if a.source in ('apple', 'google', 'bing'): n = fetch_streetlevel(a.source, d, writer, a.limit, a.zoom)
        else:
            import httpx
            with httpx.Client(timeout=60, headers={'User-Agent': USER_AGENT}) as client: n = fetch_url_source(a.source, d, client, writer, a.limit, a.licences)
    finally:
        writer.close(); save_status(tag, d)
    rec = dict(source=tag, downloaded=int(n[0]), unavailable_or_excluded=int(n[1]), failed=int(n[2]), status=d.status.value_counts().to_dict(), bytes=int(pd.to_numeric(d.bytes, errors='coerce').fillna(0).sum()), shards=len(list((PIX / tag).glob('*.tar'))), seconds=time.time() - t0, licences=a.licences, zoom=a.zoom, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (LEDGER_DIR / f'fetch_receipt_{tag}.json').write_text(json.dumps(rec, indent=1)); log(json.dumps(rec))


if __name__ == '__main__': main()

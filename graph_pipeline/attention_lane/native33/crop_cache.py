"""Stage 1 of the native 33 x 33 extraction: a crop cache of the matched rows (the 37,824 U8E8-eligible Biel rows of the city
generation) pulled out of their corpus tars by header scan (random-access tarfile: member data is seeked over, only the wanted
members are read), written to SSD shards of 2,000 rows with an index parquet per shard. Every later stage reads the cache, so
the 1,592 source tars (1,326 on the spinning Data_1) are scanned once.
Identity: members keep the corpus member name; the index carries global_index, image_uid, sample_key, image_type, source stem,
jpeg_sha256 and bytes. Resume: the cache's own finalized shard indexes are the authority (rows already cached are skipped; a
stem is rescanned only for its missing rows); receipts are never trusted over artifacts.
"""
import argparse, hashlib, json, os, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); sys.path.insert(0, str(REPO / 'graph_pipeline'))
ROOT = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
OUT = Path(os.environ.get('NATIVE33_ROOT', '/media/jubooz/DISK_3/biel_native33')); CROPS = OUT / 'crops'; ROWS = 2000
def log(m): print(f'[crop-cache {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def matched_rows(city='biel'):
    c = pd.read_parquet(ROOT / 'candidates.parquet'); b = c[(c.city == city) & c.eligible].copy(); b['stem'] = b.embedding_file.str.replace('.pt', '', regex=False)
    return b.sort_values(['stem', 'row_index_in_file']).reset_index(drop=True)


def cached_index():
    parts = [pd.read_parquet(p) for p in sorted(CROPS.glob('biel_crops-*.index.parquet'))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['global_index'])


class Writer:
    def __init__(self, tag=''):
        """tag: worker suffix ('' for the single writer, 'w1'.. for parallel scanners); shard names never collide across workers."""
        CROPS.mkdir(parents=True, exist_ok=True); self.prefix = f'biel_crops-{tag}-' if tag else 'biel_crops-'
        idx = [int(p.name[len(self.prefix):].split('.')[0]) for p in CROPS.glob(f'{self.prefix}*.index.parquet') if p.name[len(self.prefix):].split('.')[0].isdigit()]
        self.k = (max(idx) + 1) if idx else 0; self.tar = None; self.rows = []
    def add(self, member, data, meta):
        if self.tar is None: self.path = CROPS / f'{self.prefix}{self.k:06d}.tar'; self.tmp = self.path.with_suffix('.tar.tmp'); self.tar = tarfile.open(self.tmp, 'w'); self.rows = []
        ti = tarfile.TarInfo(member); ti.size = len(data); ti.mtime = int(time.time()); self.tar.addfile(ti, __import__('io').BytesIO(data)); self.rows.append(dict(member=member, bytes=len(data), cache_shard=self.path.name, **meta))
        if len(self.rows) >= ROWS: self.close()
    def close(self):
        if self.tar is None: return
        self.tar.close(); pd.DataFrame(self.rows).to_parquet(self.tmp.with_suffix('.index.parquet.tmp'), index=False); os.replace(self.tmp, self.path); os.replace(self.tmp.with_suffix('.index.parquet.tmp'), self.path.with_suffix('.index.parquet'))
        log(f'finalized {self.path.name} ({len(self.rows)} rows)'); self.k += 1; self.tar = None; self.rows = []


def main():
    import extract_vitl_patch_stream as X
    ap = argparse.ArgumentParser(); ap.add_argument('--city', default='biel'); ap.add_argument('--limit-stems', type=int, default=0); ap.add_argument('--worker', default='', help='w/N: this process scans the stems with hash(stem) % N == w (parallel scanners; the receipt is written by the last one)'); a = ap.parse_args()
    rows = matched_rows(a.city); have = set(cached_index().global_index.astype(int)) if len(cached_index()) else set()
    todo = rows[~rows.global_index.isin(have)]
    if a.worker:
        wi, wn = [int(x) for x in a.worker.split('/')]; todo = todo[todo.stem.map(lambda st: int(hashlib.sha1(st.encode()).hexdigest(), 16) % wn == wi)]
    log(f'{a.city}: {len(rows)} matched rows; {len(have)} cached; {len(todo)} to cache in {todo.stem.nunique()} tars (worker {a.worker or "single"})')
    w = Writer(tag=f'w{a.worker.split("/")[0]}' if a.worker else ''); t0 = time.time(); n_ok = n_missing = 0; unresolved = []
    for k, (stem, g) in enumerate(todo.groupby('stem', sort=True)):
        if a.limit_stems and k >= a.limit_stems: break
        tar = X.resolve_tar(stem)
        if tar is None: unresolved.append(stem); continue
        wanted = {X.member_name(r.sample_key, r.image_type): r for r in g.itertuples()}; found = 0
        with tarfile.open(tar, 'r|') as tf:               # STREAMING: one sequential read per tar (random-access header scans on the exFAT spinning drive cost 24 ms per member: 244 s for a 10,000-member expansion tar, measured 2026-09-30 23:52)
            for m in tf:
                r = wanted.pop(m.name, None)
                if r is None or not m.isfile(): continue
                b = tf.extractfile(m).read(); w.add(m.name, b, dict(global_index=int(r.global_index), image_uid=str(r.image_uid), sample_key=str(r.sample_key), image_type=str(r.image_type), source=str(r.source), source_stem=stem, source_tar=tar, jpeg_sha256=hashlib.sha256(b).hexdigest())); found += 1
                if not wanted: break
        n_ok += found; n_missing += len(wanted)
        if wanted: log(f'{stem}: {len(wanted)} wanted members absent from {tar}')
        if (k + 1) % 100 == 0: log(f'{k + 1}/{todo.stem.nunique()} tars; {n_ok} rows cached; {(time.time() - t0) / 60:.1f} min')
    w.close(); idx = cached_index(); rec = dict(city=a.city, matched_rows=int(len(rows)), cached_rows=int(idx.global_index.nunique()), members_absent=n_missing, unresolved_stems=unresolved, shards=int(idx.cache_shard.nunique()) if len(idx) else 0, seconds=round(time.time() - t0, 1), written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if rec['cached_rows'] == rec['matched_rows']: (OUT / f'crop_cache_receipt_{a.city}.json').write_text(json.dumps(rec, indent=1))   # the receipt exists only when the cache is complete (parallel workers: the last one writes it)
    log(json.dumps(rec)); return 0 if rec['cached_rows'] == rec['matched_rows'] else 2


if __name__ == '__main__': sys.exit(main())

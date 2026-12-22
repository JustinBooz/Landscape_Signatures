#!/usr/bin/env python3
"""Worklists for the corpus's own processing scripts (DECISIONS 2026-09-30: new Biel images handled exactly like the v2
dataset). Emits, per source, a parquet with the manifest-branch columns `reproject_fix.py` reads (source, suffix, pano_id,
image_type, embedding_file, sample_key, lat, lon, global_index, is_ugc, capture_date), two suffix rows per panorama:
google / bing: 0_180 and 90_270 (equirect / cube -> fov90 + fov72 crops); apple: face0_face2 and face1_face3 with
embedding_file = the staged face tar ('biel-apple-NNNNNN.pt'), read from the staging manifests. Flickr / Commons cuts keep
the full harvest columns for the fetch-and-pack scripts. Usage: worklists.py [--source all|google|bing|apple|flickr|commons]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fetch as F
OUT = F.LEDGER_DIR / 'worklists'; OUT.mkdir(exist_ok=True)


def ledger_candidates(source):
    L = pd.read_parquet(F.LEDGER_DIR / 'ledger.parquet'); return L[(L.source == source) & (L.status != 'held')].drop_duplicates('source_id', keep='first')


def pano_rows(d, source, suffixes, embedding_of=None):
    rows = []
    for r in d.itertuples():
        pid = str(r.source_id).split('_')[0] if source == 'apple' else str(r.source_id); ef = embedding_of(r) if embedding_of else None
        if embedding_of and ef is None: continue
        for suf in suffixes:
            rows.append(dict(source=source, suffix=suf, pano_id=pid, image_type='img1', embedding_file=ef, sample_key=f'unified_{pid}_{suf}', lat=float(r.lat), lon=float(r.lon), global_index=None, is_ugc=False, capture_date=str(r.captured_at) if pd.notna(r.captured_at) else None))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', default='all'); a = ap.parse_args(); want = ['google', 'bing', 'apple', 'flickr', 'commons'] if a.source == 'all' else [a.source]
    for src in want:
        if src in ('google', 'bing'):
            w = pano_rows(ledger_candidates(src), src, ['0_180', '90_270']); w.to_parquet(OUT / f'{src}.parquet'); print(src, 'worklist rows', len(w), 'panoramas', w.pano_id.nunique())
        elif src == 'apple':
            staged = {}
            for m in sorted(F.stage_dir('apple').glob('biel-apple-*.manifest.json')):
                tar = m.name.replace('.manifest.json', '.tar')
                for e in json.loads(m.read_text()): staged[str(e['source_id'])] = tar.replace('.tar', '.pt')
            d = ledger_candidates('apple'); w = pano_rows(d, 'apple', ['face0_face2', 'face1_face3'], embedding_of=lambda r: staged.get(str(r.source_id))); w.to_parquet(OUT / 'apple.parquet'); print('apple worklist rows', len(w), 'panoramas staged', w.pano_id.nunique() if len(w) else 0, 'of', len(d))
        else:
            cat = pd.read_parquet(F.REPO / f'v2_data/{src}/photos.parquet'); ids = set(ledger_candidates(src).source_id.astype(str)); key = 'photo_id' if src == 'flickr' else 'pageid'
            cut = cat[cat[key].astype(str).isin(ids)]; cut.to_parquet(OUT / f'{src}_photos.parquet'); print(src, 'photos cut', len(cut), 'of', len(ids), 'ledger candidates (refreshed rows absent from the catalogue are fetched by fetch.py)')


if __name__ == '__main__': main()

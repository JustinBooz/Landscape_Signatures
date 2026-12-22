#!/usr/bin/env python3
"""Corpus views of the proposed study sites and their alternatives, for the review page (Claude, 2026-10-10).

For every single-site capture in proposal.json (proposal + alternatives): its canonical supported views (views.parquet), joined to the
ViT-L manifest by global_index, extracted from the corrected-crop tars by a sequential stream per archive that stops once every wanted member
is read (member order does not follow embedding rows here); archives opened through corpus_tars.resolve + verify_identity. Thumbnails 512 px, JPEG 85, with pixel sha256 of the raw member. Also records each view's provider identity (source,
pano_id, mapillary_image_id, lat/lon, capture date) for exact-ID panorama acquisition. Output: <selection>/images/, frames.parquet, IMAGES.json.
"""
import hashlib, io, json, os, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds
from PIL import Image

ROOT = Path('/home/jubooz/landscape_signatures'); sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
import corpus_tars as Tz
SEL = Path(os.environ.get('PANEL_OUT', '/media/jubooz/DISK_4/study_panel_20261010/selection')); IMG = SEL / 'images'
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')


def log(m): print(f'[{time.strftime("%H:%M:%S")}] panel_images: {m}', flush=True)


def main():
    t0 = time.time(); IMG.mkdir(parents=True, exist_ok=True)
    prop = json.loads((SEL / 'proposal.json').read_text())
    caps = [s['capture_id'] for s in prop['singles']] + [a['capture_id'] for k, v in prop['alternatives'].items() if k.startswith('single') for a in v]
    caps = sorted(set(int(c) for c in caps))
    views = pd.read_parquet(REL / 'views.parquet', columns=['global_index', 'capture_id', 'view_in_capture', 'n_usable'])
    views = views[views.capture_id.isin(caps)]
    man = ds.dataset(ROOT / 'graph_pipeline/outputs_v2_vitl/manifest.parquet').to_table(
        columns=['global_index', 'embedding_file', 'row_index_in_file', 'sample_key', 'image_type', 'source', 'pano_id', 'mapillary_image_id',
                 'lat', 'lon', 'capture_date', 'fov'], filter=ds.field('global_index').isin(views.global_index.tolist())).to_pandas()
    frames = views.merge(man, on='global_index', how='inner').sort_values(['capture_id', 'view_in_capture'])
    log(f'{len(caps)} captures, {len(frames)} views')
    efs = sorted(frames.embedding_file.unique()); rec = []
    for ef in efs:
        want = {Tz.member_name(f): f for f in frames[frames.embedding_file == ef].itertuples() if not (IMG / f'{f.global_index}.jpg').exists()}
        for f in frames[frames.embedding_file == ef].itertuples():
            if (IMG / f'{f.global_index}.jpg').exists(): rec.append(dict(global_index=int(f.global_index), file=f'{f.global_index}.jpg', status='present'))
        if not want: continue
        tp, status = Tz.resolve(ef, True); Tz.verify_identity(tp, Tz.stem_of(ef))
        with tarfile.open(tp, mode='r|') as tf:                      # sequential stream; member order does not follow embedding rows
            for m in tf:
                f = want.pop(m.name, None)
                if f is None: continue
                raw = tf.extractfile(m).read(); im = Image.open(io.BytesIO(raw)).convert('RGB'); im.thumbnail((512, 512))
                dest = IMG / f'{f.global_index}.jpg'; tmp = dest.with_suffix('.tmp.jpg'); im.save(tmp, quality=85); tmp.replace(dest)
                rec.append(dict(global_index=int(f.global_index), file=dest.name, tar=str(tp), identity_status=status, pixel_sha256=hashlib.sha256(raw).hexdigest()))
                if not want: break
        rec += [dict(global_index=int(f.global_index), status='not_found') for f in want.values()]
        log(f'{ef}: done ({time.time() - t0:.0f} s)')
    frames.to_parquet(SEL / 'frames.parquet')
    ok = sum(1 for r in rec if r.get('file')); (SEL / 'IMAGES.json').write_text(json.dumps(dict(captures=len(caps), views=len(frames), extracted=ok, records=rec,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=time.time() - t0), indent=1))
    log(f'{ok}/{len(frames)} views extracted in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

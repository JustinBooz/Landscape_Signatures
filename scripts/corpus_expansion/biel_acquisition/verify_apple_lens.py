"""Contact sheet of the Apple panoramas reprojected with fallback lens constants (4) or a neighbour's lens metadata (sample of 8),
beside normally resolved panoramas from the same shards (4), all four fov_capped views per row (2026-10-01 distortion audit)."""
import glob, io, tarfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
D = Path('/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/apple'); O = Path('/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit')
parts = []
for k, f in enumerate(sorted((D / 'status').glob('status-*.parquet'))): s = pd.read_parquet(f); s['chunk'] = k; parts.append(s)
s = pd.concat(parts, ignore_index=True); s['pano_id'] = s.pano_id.astype(str)
fb = s[s.resolve == 'fallback_fov'].drop_duplicates('pano_id'); nr = s[(s.resolve == 'metadata_nearest') & s.chunk.isin(fb.chunk.unique())].drop_duplicates('pano_id').head(8)
ok = s[(s.resolve == 'metadata') & s.chunk.isin(fb.chunk.unique())].drop_duplicates('pano_id').groupby('chunk').head(1)
want = {**{p: 'fallback lens constants' for p in fb.pano_id}, **{p: f'neighbour lens metadata ({d:.1f} m)' for p, d in zip(nr.pano_id, nr.metadata_donor_dist_m.astype(float))}, **{p: 'own lens metadata (reference)' for p in ok.pano_id}}
tars = sorted((D / 'fov_capped').glob('*.tar')); chunks = sorted(set(fb.chunk)); imgs = {}
for c in chunks:
    for t in tars[max(0, c - 1): c + 2]:
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
                base = m.name.split('unified_', 1)[1]; pid = base.split('_')[0]
                if pid in want: imgs.setdefault(pid, {})[base.rsplit('.', 1)[0]] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB')
        if all(p in imgs and len(imgs[p]) >= 4 for p in fb.pano_id if s[s.pano_id == p].chunk.iloc[0] == c): break
S = 300; rows = [(p, want[p], imgs[p]) for p in want if p in imgs]
W = Image.new('RGB', (4 * S, len(rows) * (S + 24)), (18, 18, 18)); dr = ImageDraw.Draw(W)
for r, (p, lab, d) in enumerate(rows):
    dr.text((6, r * (S + 24) + 5), f'apple {p}: {lab}', fill=(235, 235, 235))
    for k, key in enumerate(sorted(d)[:4]): W.paste(d[key].resize((S, S)), (k * S, r * (S + 24) + 24))
W.save(O / 'apple_lens_resolution_sheet.jpg', quality=90); print('rows', len(rows), [(p, len(d)) for p, _, d in rows])

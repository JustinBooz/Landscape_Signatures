"""Projection screen of the Biel Flickr / Commons members (2026-10-01 distortion audit): reads every member's meta (header-seek
tar scan, no image decode), flags 2:1 equirectangular frames, very wide stitched panoramas (aspect >= 2.5), and members whose
uploader tags / Commons categories name a non-rectilinear projection (360, equirectangular, spherical, fisheye, little planet,
photosphere, VR), and renders a contact sheet of the flagged members for reading by eye."""
import glob, io, json, re, tarfile
import pandas as pd
from PIL import Image, ImageDraw
D = '/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops'; O = '/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit'
PAT = re.compile(r'(equirect|360\s*°?|360deg|360x180|spheric|photosphere|photo sphere|fisheye|fish-eye|fish eye|little ?planet|tiny ?planet|stereographic|\bvr\b|panoramic ?360|insta360|ricoh ?theta|gopro ?max)', re.I)
rows = []
for src in ('flickr', 'commons'):
    for t in sorted(glob.glob(f'{D}/{src}/*.tar') + glob.glob(f'{D}/{src}/native/*.tar')):
        with tarfile.open(t, 'r:') as tf:                      # seekable mode: headers only, data skipped by seek
            for m in tf:
                if not m.name.endswith('.meta.json'): continue
                d = json.loads(tf.extractfile(m).read()); w, h = d.get('width') or 0, d.get('height') or 0
                text = ' '.join(str(d.get(k, '')) for k in ('flickr_tags', 'flickr_title', 'commons_categories', 'commons_title'))
                hit = PAT.search(text); a = (w / h) if w and h else float('nan')
                rows.append(dict(source=src, tar=t.split('/')[-1], key=m.name[:-len('.meta.json')], width=w, height=h, aspect=a, equirect_2to1=bool(h and abs(a - 2) < 0.02), wide_ge_2p5=bool(h and a >= 2.5), tall_le_0p4=bool(h and a <= 0.4), term=hit.group(0).lower() if hit else ''))
df = pd.DataFrame(rows); df['flag'] = df.equirect_2to1 | df.wide_ge_2p5 | df.tall_le_0p4 | (df.term != ''); df.to_parquet(f'{O}/ugc_projection_screen.parquet', index=False)
print(df.groupby('source').agg(members=('key', 'size'), equirect_2to1=('equirect_2to1', 'sum'), wide_ge_2p5=('wide_ge_2p5', 'sum'), tall_le_0p4=('tall_le_0p4', 'sum'), term_hits=('term', lambda s: int((s != '').sum())), flagged=('flag', 'sum')).to_string())
print('terms', df[df.term != ''].term.value_counts().head(12).to_dict())
f = df[df.flag]; want = {(r.tar, r.key) for r in f.itertuples()}; ims = {}
for t in sorted(set(f.tar)):
    path = glob.glob(f'{D}/*/{t}') + glob.glob(f'{D}/*/native/{t}')
    with tarfile.open(path[0], 'r:') as tf:
        for m in tf:
            k = m.name.rsplit('.', 2)[0]
            if m.name.endswith('.jpg') and (t, k) in want: im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'); im.thumbnail((360, 270)); ims[(t, k)] = im
S, H, cols = 360, 270, 5; items = [(r, ims.get((r.tar, r.key))) for r in f.itertuples()]; items = [x for x in items if x[1] is not None][:60]
W = Image.new('RGB', (cols * S, max(1, (len(items) + cols - 1) // cols) * (H + 18)), (18, 18, 18)); dr = ImageDraw.Draw(W)
for n, (r, im) in enumerate(items):
    x, y = (n % cols) * S, (n // cols) * (H + 18); W.paste(im, (x, y + 18)); dr.text((x + 4, y + 3), f'{r.source} {r.key[:14]} {r.width}x{r.height} {r.term}', fill=(235, 235, 235))
W.save(f'{O}/ugc_projection_flagged.jpg', quality=88); print('flagged rendered', len(items), 'of', len(f))

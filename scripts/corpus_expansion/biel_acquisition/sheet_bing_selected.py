"""Contact sheets of selected Bing panoramas from the audit's measurements (bing_seams.parquet): pass-flagged near-uniform
(blank-view) panoramas, the lowest seam-continuity panoramas of the random sample, and the strongest internal seams. Streams the
fov90 tars once and stops when every wanted panorama is found."""
import glob, io, tarfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
D = '/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit'; ORDER = [('0_180', 'img1'), ('90_270', 'img1'), ('0_180', 'img2'), ('90_270', 'img2')]
s = pd.read_parquet(f'{D}/bing_seams.parquet'); s = s[s.complete.astype(bool)].copy(); s['random'] = s['random'].astype(bool); s['pass_flagged'] = s['pass_flagged'].astype(bool)
groups = {'flagged_near_uniform': s[s.pass_flagged & s['flags'].astype(str).str.contains('near_uniform')].sample(12, random_state=0).pano_id.tolist(),
          'flagged_black': s[s.pass_flagged & s['flags'].astype(str).str.contains('frac_black')].sample(min(8, int((s.pass_flagged & s['flags'].astype(str).str.contains('frac_black')).sum())), random_state=0).pano_id.tolist(),
          'random_worst_seams': s[s['random']].sort_values('seam_corr_mean').pano_id.head(10).tolist(),
          'random_internal_seams': s[s['random']].sort_values('internal_seam_max', ascending=False).pano_id.head(10).tolist()}
want = {p for v in groups.values() for p in v}; imgs = {}
for t in sorted(glob.glob('/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/bing/fov90/*.tar')):
    with tarfile.open(t, 'r|') as tf:
        for m in tf:
            if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
            base = m.name.split('unified_', 1)[1]; pid = base.rsplit('_', 2)[0]
            if pid not in want: continue
            imgs.setdefault(pid, {})[('_'.join(base.rsplit('.', 2)[0].rsplit('_', 2)[1:]), m.name.rsplit('.', 2)[1])] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB')
    if all(p in imgs and len(imgs[p]) == 4 for p in want): break
S = 260; meas = s.set_index('pano_id')
for name, pids in groups.items():
    pids = [p for p in pids if p in imgs and all(k in imgs[p] for k in ORDER)]
    W = Image.new('RGB', (4 * S, len(pids) * (S + 22)), (18, 18, 18)); dr = ImageDraw.Draw(W)
    for r, p in enumerate(pids):
        m = meas.loc[p]; dr.text((6, r * (S + 22) + 4), f'pano {p}: seam corr {m.seam_corr_mean:.2f}, internal seam {m.internal_seam_max:.0f}, flags {m["flags"]}', fill=(235, 235, 235))
        for k, key in enumerate(ORDER): W.paste(imgs[p][key].resize((S, S)), (k * S, r * (S + 22) + 22))
    W.save(f'{D}/bing_sheet_{name}.jpg', quality=88); print(name, len(pids))

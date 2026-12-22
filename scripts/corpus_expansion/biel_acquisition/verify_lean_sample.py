"""Vertical-lean distribution of reprojected crops for any source (2026-10-01 distortion audit): reads the first members of
every tar under <root> (header-seek), measures each crop's lean with verify_tilt.vertical_tilt (known-answer checked: a +/-3
degree rotation moves it by +2.8 / -2.5), and summarises it next to the corpus Google reference (|median| 1.1, p90 5.7, share
above 4 degrees 17 %). Usage: verify_lean_sample.py --source google|apple --root <dir with tars> [--per-tar 120]"""
import argparse, glob, io, json, sys, tarfile
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/corpus_expansion/biel_acquisition'); import verify_tilt as V
O = '/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit'
ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--root', required=True); ap.add_argument('--per-tar', type=int, default=120); a = ap.parse_args()
rows = []
for t in sorted(glob.glob(f'{a.root}/*.tar')):
    n = 0
    with tarfile.open(t, 'r:') as tf:
        for m in tf:
            if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
            tilt, k = V.vertical_tilt(np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'))); rows.append(dict(tar=t.split('/')[-1], member=m.name, tilt=tilt, n_lines=k)); n += 1
            if n >= a.per_tar: break
df = pd.DataFrame(rows); df.to_parquet(f'{O}/{a.source}_biel_lean.parquet', index=False); ok = df.dropna(subset=['tilt'])
s = dict(source=a.source, crops_read=int(len(df)), crops_measured=int(len(ok)), abs_median=float(ok.tilt.abs().median()), abs_p90=float(ok.tilt.abs().quantile(0.9)), share_gt_2=float((ok.tilt.abs() > 2).mean()), share_gt_4=float((ok.tilt.abs() > 4).mean()), signed_mean=float(ok.tilt.mean()), reference='corpus google: abs_median 1.11, abs_p90 5.71, share_gt_2 0.39, share_gt_4 0.17, signed_mean -0.18')
(open(f'{O}/{a.source}_biel_lean_summary.json', 'w')).write(json.dumps(s, indent=1)); print(json.dumps(s))

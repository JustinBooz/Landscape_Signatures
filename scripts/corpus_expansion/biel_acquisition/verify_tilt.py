"""Horizon / vertical tilt of reprojected crops (Bing attitude question, 2026-10-01). For the panoramas of a pitch/roll sample,
read the four fov90 crops and measure the tilt of near-vertical structure (building edges, poles): Canny + probabilistic Hough,
segments within 20 degrees of vertical and >= 40 px long, length-weighted median angle from vertical (+ = clockwise lean).
Upright crops give ~0 with small spread; an uncorrected camera roll R shows as a consistent lean of about +/-R in the front and
back views. Reports the tilt per view, its correlation with the recorded roll / pitch, and the same measurement on corpus Google
crops as the reference (Google serves tilt-corrected panoramas).
Usage: verify_tilt.py --source bing --sample <pitch_roll parquet> | --source google_corpus --n 200
"""
import argparse, io, json, sys, tarfile, glob
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image
OUT = Path('/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit')
ORDER = [('0_180', 'img1'), ('90_270', 'img1'), ('0_180', 'img2'), ('90_270', 'img2')]


def vertical_tilt(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); e = cv2.Canny(g, 60, 160); L = cv2.HoughLinesP(e, 1, np.pi / 360, 30, minLineLength=45, maxLineGap=3)
    if L is None: return np.nan, 0
    ang = []; w = []
    for x1, y1, x2, y2 in L[:, 0]:
        if y2 < y1: x1, y1, x2, y2 = x2, y2, x1, y1                          # orient every segment top -> bottom (image y grows downward)
        dx, dy = float(x2 - x1), float(y2 - y1)
        if dy <= 0: continue
        a = np.degrees(np.arctan2(dx, dy))                                     # signed angle from vertical: + = bottom end lies to the right
        if abs(a) <= 10 and np.hypot(dx, dy) >= 45: ang.append(a); w.append(np.hypot(dx, dy))
    if len(ang) < 3: return np.nan, len(ang)
    o = np.argsort(ang); c = np.cumsum(np.asarray(w)[o]); return float(np.asarray(ang)[o][np.searchsorted(c, c[-1] / 2)]), len(ang)


def crops_from_tars(tars, want, max_per_tar=None):
    out = {}
    for t in tars:
        here = set()
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if max_per_tar and len(here) >= max_per_tar and m.name.endswith('.img1.jpg'): break
                if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
                pid = m.name.split('unified_', 1)[1].rsplit('_', 2)[0]
                if pid not in want: continue
                here.add(pid)
                suf = '_'.join(m.name.split('unified_', 1)[1].rsplit('.', 2)[0].rsplit('_', 2)[1:]); tag = m.name.rsplit('.', 2)[1]
                out.setdefault(pid, {})[(suf, tag)] = np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--sample', default=None); ap.add_argument('--n', type=int, default=200); ap.add_argument('--max-per-tar', type=int, default=None); a = ap.parse_args()
    if a.source == 'bing':
        S = pd.read_parquet(a.sample).dropna(subset=['roll']); want = set(S.id.astype(str)); tars = sorted(glob.glob('/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/bing/fov90/*.tar')); max_per_tar = a.max_per_tar
    else:
        tars = sorted(glob.glob('/home/jubooz/landscape_signatures/v2_data/corrected_crops/google/fov90/*.tar'))[1:6]; S = None; want = None; max_per_tar = None
        names = set()
        for t in tars:
            with tarfile.open(t, 'r|') as tf:
                for m in tf:
                    if m.name.endswith('.img1.jpg') and 'unified_' in m.name: names.add(m.name.split('unified_', 1)[1].rsplit('_', 2)[0])
        want = set(np.random.default_rng(0).choice(sorted(names), min(a.n, len(names)), replace=False))
    C = crops_from_tars(tars, want, max_per_tar); rows = []
    for pid, d in C.items():
        for k, key in enumerate(ORDER):
            if key in d: t, n = vertical_tilt(d[key]); rows.append(dict(pano_id=pid, view=k, tilt=t, n_lines=n))
    df = pd.DataFrame(rows)
    if S is not None: df = df.merge(S.rename(columns={'id': 'pano_id'})[['pano_id', 'pitch', 'roll']], on='pano_id', how='left'); df['roll_deg'] = np.degrees(df.roll); df['pitch_deg'] = np.degrees(df.pitch)
    df.to_parquet(OUT / f'{a.source}_tilt.parquet', index=False); ok = df.dropna(subset=['tilt'])
    summ = dict(source=a.source, panoramas=int(df.pano_id.nunique()), crops_measured=int(len(ok)), abs_tilt_median=float(ok.tilt.abs().median()), abs_tilt_p90=float(ok.tilt.abs().quantile(0.9)), share_abs_tilt_gt_2=float((ok.tilt.abs() > 2).mean()), share_abs_tilt_gt_4=float((ok.tilt.abs() > 4).mean()), per_view_mean_tilt={int(v): float(g.tilt.mean()) for v, g in ok.groupby('view')})
    if S is not None:
        for v, g in ok.groupby('view'): summ[f'corr_tilt_roll_view{v}'] = float(np.corrcoef(g.tilt, g.roll_deg)[0, 1]) if len(g) > 10 else None; summ[f'corr_tilt_pitch_view{v}'] = float(np.corrcoef(g.tilt, g.pitch_deg)[0, 1]) if len(g) > 10 else None
        f = ok[ok.view == 0]; A = np.vstack([f.roll_deg, np.ones(len(f))]).T; summ['slope_front_tilt_on_roll'] = float(np.linalg.lstsq(A, f.tilt, rcond=None)[0][0]) if len(f) > 10 else None
    (OUT / f'{a.source}_tilt_summary.json').write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == '__main__': main()

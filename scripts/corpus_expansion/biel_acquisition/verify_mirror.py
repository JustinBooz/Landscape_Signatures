"""Mirror / heading check of the Biel Bing crops against corpus Google crops at the same spot (2026-10-01). Seam continuity
cannot detect a whole-panorama left-right mirror (each face mirrored AND the face order reversed joins seamlessly), so: for Bing
panoramas with a corpus Google panorama within 6 m, match every Bing fov90 view against every Google view and against the
horizontally FLIPPED Google views (SIFT, ratio 0.75, RANSAC homography inliers). Correct orientation: the best normal match beats
the best flipped match on nearly every pair; a mirrored Bing source flips that.
"""
import glob, io, json, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image
R = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(R / 'scripts/archive_ingestion')); import extract_vitl_patch_stream as X
from pyproj import Transformer
OUT = R / 'v2_data/biel_acquisition_20260930/distortion_audit'; ORDER = [('0_180', 'img1'), ('90_270', 'img1'), ('0_180', 'img2'), ('90_270', 'img2')]
sift = cv2.SIFT_create(nfeatures=1500); bf = cv2.BFMatcher()


def inliers(a, b):
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), None); kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8: return 0
    good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8: return 0
    H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def main(n_bing_per_tar=6, max_pairs=48):
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
    cand = pd.read_parquet(R / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/candidates.parquet')
    g = cand[(cand.city == 'biel') & (cand.source == 'google') & cand.sample_key.astype(str).str.endswith('_0_180')].copy(); g['pano'] = g.sample_key.str.replace('unified_', '', regex=False).str.rsplit('_', n=2).str[0]
    g = g.drop_duplicates('pano'); gx = g[['lv95_easting', 'lv95_northing']].to_numpy()
    # Bing panoramas WITH a corpus Google panorama within 6 m (ledger positions), streamed from each fov90 tar until n are found
    from scipy.spatial import cKDTree
    L = pd.read_parquet(R / 'v2_data/biel_acquisition_20260930/ledger.parquet'); lb = L[L.source == 'bing']; dd, _ = cKDTree(gx).query(lb[['lv95_e', 'lv95_n']].to_numpy()); near = set(lb.source_id.astype(str)[dd <= 6.0])
    bing = {}
    for t in sorted(glob.glob('/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/bing/fov90/*.tar')):
        got = {}; meta = {}; seen = set()
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if 'unified_' not in m.name: continue
                base = m.name.split('unified_', 1)[1]; pid = base.rsplit('_', 2)[0]; seen.add(pid)
                if pid not in near: continue
                if pid not in got and len(got) >= n_bing_per_tar: break
                if len(seen) > 1500: break
                if m.name.endswith('.meta.json'): meta.setdefault(pid, json.loads(tf.extractfile(m).read())); continue
                if m.name.endswith('.jpg'): got.setdefault(pid, {})[('_'.join(base.rsplit('.', 2)[0].rsplit('_', 2)[1:]), m.name.rsplit('.', 2)[1])] = np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'))
        for pid, d in got.items():
            if all(k in d for k in ORDER) and pid in meta: bing[pid] = (d, meta[pid])
    pairs = []
    for pid, (d, meta) in bing.items():
        e, n = tr.transform(meta['lon'], meta['lat']); dist = np.hypot(gx[:, 0] - e, gx[:, 1] - n); j = int(dist.argmin())
        if dist[j] <= 6.0: pairs.append((pid, g.iloc[j], float(dist[j])))
    pairs = pairs[:max_pairs]; print(f'{len(bing)} Bing panoramas read; {len(pairs)} with a corpus Google panorama within 6 m', flush=True)
    rows = []
    for pid, gr, dist in pairs:
        stem = str(gr.embedding_file).replace('.pt', ''); tar = X.resolve_tar(stem)
        if tar is None: continue
        want = {f"{gr.sample_key}.img1.jpg", f"{gr.sample_key}.img2.jpg", f"{gr.sample_key.replace('_0_180', '_90_270')}.img1.jpg", f"{gr.sample_key.replace('_0_180', '_90_270')}.img2.jpg"}; G = {}
        with tarfile.open(tar) as tf:
            for m in tf:
                if m.name in want: G[m.name] = np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'))
                if len(G) == 4: break
        if len(G) < 4: continue
        Gv = list(G.values()); B = [bing[pid][0][k] for k in ORDER]
        normal = np.array([[inliers(b, gv) for gv in Gv] for b in B]); flipped = np.array([[inliers(b, gv[:, ::-1].copy()) for gv in Gv] for b in B])
        rows.append(dict(bing=pid, google=str(gr.pano), dist_m=dist, best_normal=int(normal.max()), best_flipped=int(flipped.max()), per_view_normal=normal.max(1).tolist(), per_view_flipped=flipped.max(1).tolist()))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows, columns=['bing', 'google', 'dist_m', 'best_normal', 'best_flipped', 'per_view_normal', 'per_view_flipped']); df.to_parquet(OUT / 'bing_mirror_check.parquet', index=False)
    m = df[(df.best_normal >= 25) | (df.best_flipped >= 25)]
    summ = dict(pairs=int(len(df)), matched_pairs=int(len(m)), normal_wins=int((m.best_normal > m.best_flipped).sum()), flipped_wins=int((m.best_flipped > m.best_normal).sum()), median_best_normal=float(df.best_normal.median()) if len(df) else None, median_best_flipped=float(df.best_flipped.median()) if len(df) else None)
    (OUT / 'bing_mirror_summary.json').write_text(json.dumps(summ, indent=1)); print(json.dumps(summ))


if __name__ == '__main__': main()

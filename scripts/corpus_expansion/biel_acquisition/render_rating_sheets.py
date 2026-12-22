"""Rating sheets for the Bing usability decision (user 2026-10-01 13:07; rule in DECISIONS). 120 random panoramas per source,
6 per sheet, the four views of a panorama in one row (320 px each), rows labelled only by number: Bing from the audit's seed-0
random sample (generation fov90 tars, streamed once), Google and Apple from the corpus's own Biel rows (the standard; resolved
through the corpus tar resolver). Writes rating/<source>_sheet_NN.jpg and rating/manifest.csv (sheet, row, source, pano_id,
pass_flagged, capture year, roll, pitch)."""
import glob, io, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
R = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(R / 'scripts/archive_ingestion')); import extract_vitl_patch_stream as X
A = R / 'v2_data/biel_acquisition_20260930'; O = A / 'distortion_audit/rating'; O.mkdir(parents=True, exist_ok=True)
N, PER, S = 120, 6, 320


def sheet(src, items):
    rows = []
    for k in range(0, len(items), PER):
        part = items[k:k + PER]; W = Image.new('RGB', (4 * S, len(part) * (S + 24)), (18, 18, 18)); dr = ImageDraw.Draw(W)
        for r, (pid, views, meta) in enumerate(part):
            y = r * (S + 24); dr.text((6, y + 5), f'row {r + 1}', fill=(240, 240, 240))
            for j, v in enumerate(views): W.paste(v.resize((S, S)), (j * S, y + 24))
            rows.append(dict(sheet=f'{src}_sheet_{k // PER:02d}', row=r + 1, source=src, pano_id=pid, **meta))
        W.save(O / f'{src}_sheet_{k // PER:02d}.jpg', quality=90)
    return rows


def main():
    rng = np.random.default_rng(7); man = []
    # Bing: the audit's random sample, re-shuffled
    s = pd.read_parquet(A / 'distortion_audit/bing_seams.parquet'); s = s[s['random'].astype(bool) & s['complete'].astype(bool)]
    pick = list(rng.permutation(s.pano_id.astype(str).to_numpy())[:N]); flagged = dict(zip(s.pano_id.astype(str), s['pass_flagged'].astype(bool)))
    att = pd.read_parquet(A / 'distortion_audit/bing_attitude.parquet').set_index('id')
    ORDER = [('0_180', 'img1'), ('90_270', 'img1'), ('0_180', 'img2'), ('90_270', 'img2')]; want = set(pick); got = {}
    for t in sorted(glob.glob('/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/bing/fov90/*.tar')):
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
                base = m.name.split('unified_', 1)[1]; pid = base.rsplit('_', 2)[0]
                if pid in want: got.setdefault(pid, {})[('_'.join(base.rsplit('.', 2)[0].rsplit('_', 2)[1:]), m.name.rsplit('.', 2)[1])] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB')
    items = []
    for pid in pick:
        if pid in got and all(k in got[pid] for k in ORDER):
            a = att.loc[pid] if pid in att.index else None
            items.append((pid, [got[pid][k] for k in ORDER], dict(pass_flagged=bool(flagged.get(pid, False)), year=str(a.date)[:4] if a is not None else '', roll_deg=float(np.degrees(a.roll)) if a is not None else np.nan, pitch_deg=float(np.degrees(a.pitch)) if a is not None else np.nan)))
    man += sheet('bing', items); print('bing rows', len(items), flush=True)
    # corpus references
    c = pd.read_parquet(R / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/candidates.parquet'); c = c[c.city == 'biel'].copy()
    for src, sufs in (('google', ('_0_180', '_90_270')), ('apple', ('_face0_face2', '_face1_face3'))):
        d = c[c.source == src].copy(); d['pano'] = d.sample_key.astype(str).str.replace('unified_', '', regex=False)
        for sfx in sufs: d.loc[d.pano.str.endswith(sfx), 'suffix'] = sfx
        d['pano'] = [p[:-len(x)] if isinstance(x, str) else p for p, x in zip(d.pano, d.suffix)]
        both = d.groupby('pano').suffix.nunique(); cand = sorted(both[both == 2].index); sel = list(rng.permutation(cand)[:N]); items = []
        for pid in sel:
            views = {}
            for r in d[d.pano == pid].itertuples():
                tar = X.resolve_tar(str(r.embedding_file).replace('.pt', ''))
                if tar is None: continue
                with tarfile.open(tar) as tf:
                    for it in ('img1', 'img2'):
                        try: views[(r.suffix, it)] = Image.open(io.BytesIO(tf.extractfile(f'{r.sample_key}.{it}.jpg').read())).convert('RGB')
                        except KeyError: pass
            order = [(sufs[0], 'img1'), (sufs[1], 'img1'), (sufs[0], 'img2'), (sufs[1], 'img2')]
            if all(k in views for k in order): items.append((pid, [views[k] for k in order], dict(pass_flagged=False, year='', roll_deg=np.nan, pitch_deg=np.nan)))
        man += sheet(src, items); print(src, 'rows', len(items), flush=True)
    pd.DataFrame(man).to_csv(O / 'manifest.csv', index=False); print('sheets written', pd.DataFrame(man).sheet.nunique())


if __name__ == '__main__': main()

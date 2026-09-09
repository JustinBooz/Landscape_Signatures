#!/usr/bin/env python
"""extent_analysis.py — the maximum-extent test (2026-09-03): ladder embeddings from several sites across Switzerland.

Per level: (1) coverage — median fill fraction (points supplied / 600k budget) and source mix per site (does the far field reach
everywhere? where do NaN fallbacks kick in?); (2) between-site vs within-site embedding distance (ratio > 1 ⇒ the level
separates places at that scale; → 1 ⇒ saturated); (3) site-mean embedding distance vs geographic distance between sites
(Spearman; a level that "sees" R should order sites by distance up to ~R and go flat beyond); (4) time / memory / voxels.
Reads embed/<enc>_<tile>_c<cycle>_L<k>_r<R>*.npz for every tile present. Measurements only.
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent)); from spike_analysis import stdz

ROOT = Path(__file__).resolve().parent; EMB = ROOT / 'embed'

def scene_matrix(z):
    up = z['upcast']; return up[z['node_of_scene']] if json.loads(str(z['meta']))['shared'] else up

def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else 'utonia'; cyc = sys.argv[2] if len(sys.argv) > 2 else '2024'
    files = glob.glob(str(EMB / f'{enc}*_c{cyc}_L*_r*.npz'))
    by = {}
    for f in files:
        m = re.match(rf'{enc}(?:_(\d{{4}}-\d{{4}}))?_c{cyc}_L(\d+)_r(\d+)(.*)\.npz', Path(f).name)
        if not m or m.group(4) not in ('', '_amp'): continue   # bf16 (_amp) is the production precision
        tile = m.group(1) or '2559-1142'; by.setdefault(int(m.group(2)), {})[tile] = f
    if not by: print('no ladder files'); return
    lines = []; H = lines.append; H(f'# Maximum-extent test — {enc}, cycle {cyc}\n')
    H('| level | R m | sites | fill (median, min) | src mix (median %) | between/within dist | ρ(site dist, geo dist) | enc s | vox |')
    H('|---|---|---|---|---|---|---|---|---|')
    for k in sorted(by):
        X, site, cent, fills, mixes, encs, voxs = [], [], {}, [], [], [], []
        for tile, f in sorted(by[k].items()):
            z = np.load(f); m = json.loads(str(z['meta'])); M = scene_matrix(z).astype(np.float32)
            X.append(M); site += [tile] * len(M); cent[tile] = (float(z['x'].mean()), float(z['y'].mean()))
            fills.append(float(np.median(z['fill_frac']))) if 'fill_frac' in z else None
            if 'src_mix' in z: mixes.append(z['src_mix'].sum(0) / max(z['src_mix'].sum(), 1))
            encs.append(m['enc_s_median']); voxs.append(int(np.median(z['n_vox'])))
        X = stdz(np.concatenate(X)); site = np.array(site); R = int(re.search(r'_r(\d+)', list(by[k].values())[0]).group(1))
        rng = np.random.default_rng(0); n = len(X); a = rng.integers(0, n, 200000); b = rng.integers(0, n, 200000); ok = a != b; a, b = a[ok], b[ok]
        d = np.linalg.norm(X[a] - X[b], axis=1); same = site[a] == site[b]
        ratio = float(np.median(d[~same]) / np.median(d[same])) if same.any() and (~same).any() else float('nan')
        tiles = sorted(cent); means = {t: X[site == t].mean(0) for t in tiles}
        ed, gd = [], []
        for i in range(len(tiles)):
            for j in range(i + 1, len(tiles)):
                ed.append(np.linalg.norm(means[tiles[i]] - means[tiles[j]])); gd.append(np.hypot(cent[tiles[i]][0] - cent[tiles[j]][0], cent[tiles[i]][1] - cent[tiles[j]][1]))
        rho = spearmanr(ed, gd).statistic if len(ed) > 2 else float('nan')
        mix = np.median(np.stack(mixes), 0) * 100 if mixes else np.full(4, np.nan)
        H(f"| L{k} | {R} | {len(tiles)} | {np.median(fills):.2f}, {min(fills):.2f} | pts {mix[0]:.0f} / dsm {mix[1]:.0f} / dtm {mix[2]:.0f} / glo {mix[3]:.0f} | {ratio:.2f} | {rho:+.2f} | {np.median(encs):.2f} | {int(np.median(voxs))} |")
    # ---- field levels W1-W4: the 25 m cells of the field windows are the nodes (no fill_frac: source = points)
    FIELD = ROOT / 'field'; byw = {}
    for f in glob.glob(str(FIELD / f'{enc}*_c{cyc}_W*_r*_amp.npz')):
        m = re.match(rf'{enc}(?:_(\d{{4}}-\d{{4}}))?_c{cyc}_W(\d+)_r(\d+)_amp\.npz', Path(f).name)
        if m: byw.setdefault(int(m.group(2)), {})[m.group(1) or '2559-1142'] = f
    if byw:
        H('\n## Field levels (windows; nodes = 25 m field cells)\n')
        H('| level | R m | sites | cells | between/within dist | ρ(site dist, geo dist) | enc s | vox |'); H('|---|---|---|---|---|---|---|---|')
        for k in sorted(byw):
            X, site, cent, encs, voxs = [], [], {}, [], []
            for tile, f in sorted(byw[k].items()):
                z = np.load(f); m = json.loads(str(z['meta'])); M = z['cell_feat'].astype(np.float32)
                X.append(M); site += [tile] * len(M); cent[tile] = (float(z['win_x'].mean()), float(z['win_y'].mean())); encs.append(m['enc_s_median']); voxs.append(int(np.median(z['win_n_vox'])))
            X = stdz(np.concatenate(X)); site = np.array(site); R = int(re.search(r'_r(\d+)', list(byw[k].values())[0]).group(1))
            rng = np.random.default_rng(0); n = len(X); a = rng.integers(0, n, 200000); b = rng.integers(0, n, 200000); ok = a != b; a, b = a[ok], b[ok]
            d = np.linalg.norm(X[a] - X[b], axis=1); same = site[a] == site[b]; ratio = float(np.median(d[~same]) / np.median(d[same]))
            tiles = sorted(cent); means = {t: X[site == t].mean(0) for t in tiles}; ed, gd = [], []
            for i in range(len(tiles)):
                for j in range(i + 1, len(tiles)):
                    ed.append(np.linalg.norm(means[tiles[i]] - means[tiles[j]])); gd.append(np.hypot(cent[tiles[i]][0] - cent[tiles[j]][0], cent[tiles[i]][1] - cent[tiles[j]][1]))
            rho = spearmanr(ed, gd).statistic if len(ed) > 2 else float('nan')
            H(f"| W{k} | {R} | {len(tiles)} | {n} | {ratio:.2f} | {rho:+.2f} | {np.median(encs):.2f} | {int(np.median(voxs))} |")
    H('\nReading: fill < 1 at a far level = the far-field supply does not reach (border of the national mosaic or NaN sea); between/within → 1 and ρ → flat = saturated; '
      'ρ(site distance, geographic distance) should rise with R and then flatten — that flattening radius is the measured reach of place context.')
    out = ROOT / f'EXTENT_NOTES_{enc}_c{cyc}.md'; out.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('wrote', out)

if __name__ == '__main__':
    main()

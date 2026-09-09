#!/usr/bin/env python
"""national_ladder_analysis.py — the far levels on the CH-wide node grid (2026-09-05; user ruling 3 of 2026-09-05).

Reads embed/<enc>_national_c<cycle>_L<k>_r<R>_amp.npz (encode_ladder.py --nodes euler/national_nodes_4km.csv) and measures,
per level: (1) PCs@90% of the node embeddings; (2) ρ(feature distance, geographic distance) over 300k random node pairs;
(3) the distance-decay curve: median feature distance in geographic-distance bins (4–8, 8–16, … 256–512 km) relative to
the global median — where it reaches 1.0 is the level's measured reach; (4) geographic coherence of feature neighbours:
median geographic distance of each node's 10 nearest feature neighbours vs the random expectation; (5) level-to-level CKA
(which far levels carry the same information). Measurements only; nothing is a finding about Switzerland.
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent)); from spike_analysis import stdz, pca_stats, cka

ROOT = Path(__file__).resolve().parent; EMB = ROOT / 'embed'
BINS = [(4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]

def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else 'utonia'; cyc = sys.argv[2] if len(sys.argv) > 2 else '2024'
    files = {}
    for f in glob.glob(str(EMB / f'{enc}_national_c{cyc}_L*_r*_amp.npz')):
        m = re.search(r'_L(\d+)_r(\d+)_amp', f); files[int(m.group(1))] = (int(m.group(2)), f)
    if not files: print('no national ladder files'); return
    lines = []; H = lines.append; H(f'# National far-level grid — {enc}, cycle {cyc}\n'); rng = np.random.default_rng(0)
    H('| level | R m | nodes | fill (median, min) | PCs@90% | ρ(feat dist, geo dist) [null] | decay: d(bin)/global for ' + ', '.join(f'{a}–{b} km' for a, b in BINS) + ' | kNN10 geo km (random) |')
    H('|---|---|---|---|---|---|---|---|')
    X_by = {}
    for k in sorted(files):
        R, f = files[k]; z = np.load(f); X = stdz(z['upcast'].astype(np.float32)); x, y = z['x'], z['y']; n = len(X); X_by[k] = X
        fill = z['fill_frac'] if 'fill_frac' in z else np.ones(n)
        a = rng.integers(0, n, 300000); b = rng.integers(0, n, 300000); ok = a != b; a, b = a[ok], b[ok]
        geo = np.hypot(x[a] - x[b], y[a] - y[b]) / 1000.0; d = np.linalg.norm(X[a] - X[b], axis=1); perm = rng.permutation(n); dn = np.linalg.norm(X[perm][a] - X[perm][b], axis=1)
        gmed = np.median(d); decay = []
        for lo, hi in BINS:
            s = (geo >= lo) & (geo < hi); decay.append(f'{np.median(d[s]) / gmed:.2f}' if s.sum() > 200 else '—')
        # feature kNN geographic coherence (no all-pairs: chunked)
        kk = 10; geo_knn = np.empty(n)
        for i0 in range(0, n, 512):
            D = np.linalg.norm(X[i0:i0 + 512, None, :] - X[None, :, :], axis=2); D[np.arange(D.shape[0]), np.arange(i0, i0 + D.shape[0])] = np.inf
            nn = np.argpartition(D, kk, axis=1)[:, :kk]
            geo_knn[i0:i0 + D.shape[0]] = np.median(np.hypot(x[i0:i0 + D.shape[0], None] - x[nn], y[i0:i0 + D.shape[0], None] - y[nn]), axis=1) / 1000.0
        rnd = np.median(np.hypot(x[a] - x[b], y[a] - y[b])) / 1000.0
        H(f"| L{k} | {R} | {n} | {np.median(fill):.2f}, {fill.min():.2f} | {pca_stats(X)['n90']} | {spearmanr(geo, d).statistic:+.3f} [{spearmanr(geo, dn).statistic:+.3f}] | {' · '.join(decay)} | {np.median(geo_knn):.0f} ({rnd:.0f}) |")
    ks = sorted(X_by); H('\n## Level-to-level CKA (same nodes)\n'); H('| | ' + ' | '.join(f'L{k}' for k in ks) + ' |'); H('|---|' + '---|' * len(ks))
    for i in ks: H(f'| L{i} | ' + ' | '.join(f'{cka(X_by[i], X_by[j]):.2f}' if j >= i else '' for j in ks) + ' |')
    H('\nReading: the decay curve rises toward 1.0 with geographic distance; the bin where it first reaches ~1.0 is the level\'s measured reach. kNN10 geo km far below the random median = feature neighbours are geographic neighbours. '
      'High CKA between adjacent far levels = redundant levels (candidates to drop from the production ladder).')
    out = ROOT / f'NATIONAL_LADDER_NOTES_{enc}_c{cyc}.md'; out.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('wrote', out)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Check exact 8x8 residual-atom activity on the frozen near-cutoff photos."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
PANEL = BASE / 'landscape_eligible_photo_probe'
OUT = PANEL / 'region_codes'
CODES = Path('/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv')
POOLED = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
ATOMS = (3826, 3213, 1587)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    rows = pd.read_parquet(PANEL / 'selection.parquet')
    assert len(rows) == 48 and rows.image_uid.is_unique
    assert json.loads((PANEL / 'photographs.complete.json').read_text())['images'] == 48
    OUT.mkdir(exist_ok=True)
    results, sources = [], []
    for file, frame in rows.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        cp = CODES / f'{stem}.codes.npz'
        gp = CODES / f'{stem}.global_index.npy'
        npth = CODES / f'{stem}.norms.npy'
        pp = POOLED / f'{stem}.means.npz'
        with np.load(cp, allow_pickle=False) as z:
            ip, ix, val = z['indptr'], z['indices'], z['data']
        gi = np.load(gp)
        norms = np.load(npth)
        with np.load(pp, allow_pickle=False) as z:
            pg, pip, pix, pv = z['global_index'], z['indptr'], z['indices'], z['data']
        assert np.array_equal(gi, pg)
        assert len(ip) == len(gi) * 64 + 1 and len(norms) == len(gi) * 64
        pos = {int(g): k for k, g in enumerate(gi)}
        for row in frame.itertuples():
            k = pos[int(row.global_index)]
            pooled = np.zeros(32768, np.float64)
            shares = {atom: [] for atom in ATOMS}
            valid = 0
            for j in range(64):
                ri = k * 64 + j
                if not np.isfinite(norms[ri]) or norms[ri] <= 0:
                    continue
                ai = ix[ip[ri]:ip[ri + 1]]
                av = np.maximum(np.asarray(val[ip[ri]:ip[ri + 1]], np.float64), 0)
                total = av.sum()
                if total <= 0:
                    continue
                np.add.at(pooled, ai, av)
                for atom in ATOMS:
                    shares[atom].append(float(av[ai == atom].sum() / total))
                valid += 1
            assert valid > 0
            pooled /= valid
            saved = np.zeros(32768, np.float64)
            s = slice(pip[k], pip[k + 1])
            saved[pix[s]] = pv[s]
            error = float(np.max(np.abs(saved - pooled)))
            assert error < 2e-3, (row.image_uid, error)
            result = dict(image_uid=row.image_uid, global_index=int(row.global_index),
                          source=row.source, band=row.band, tunnel_mass=float(row.tunnel_mass),
                          night_mass=float(row.night_mass), embedding_file=file,
                          valid_regions=valid, max_pooled_error=error)
            for atom in ATOMS:
                a = np.asarray(shares[atom])
                result[f'atom_{atom}_pooled_share'] = float(pooled[atom] / pooled.sum())
                result[f'atom_{atom}_region_mean'] = float(a.mean())
                result[f'atom_{atom}_occupancy_005'] = float(np.mean(a >= .05))
                result[f'atom_{atom}_occupancy_010'] = float(np.mean(a >= .10))
            results.append(result)
        sources.append(dict(stem=stem, count=len(frame), codes_sha256=sha(cp),
                            index_sha256=sha(gp), norms_sha256=sha(npth), pooled_sha256=sha(pp)))
        print('localized', stem, len(frame), flush=True)
    table = pd.DataFrame(results).sort_values(['source', 'band', 'image_uid'])
    assert len(table) == 48
    table.to_parquet(OUT / 'per_image.parquet', index=False)
    table.to_csv(OUT / 'per_image.csv', index=False)
    report = dict(complete=True, rows=len(table), max_pooled_error=float(table.max_pooled_error.max()),
                  sources=sources, inputs={str(p):sha(p) for p in [PANEL/'selection.parquet',
                  PANEL/'photographs.complete.json', Path(__file__)]},
                  products={p:sha(OUT / p) for p in ['per_image.parquet', 'per_image.csv']},
                  scope='Selected near-cutoff photographs; does not estimate all-corpus error.')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(table[['source','image_uid','tunnel_mass','atom_3826_pooled_share',
                 'atom_3826_occupancy_005']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

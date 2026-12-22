#!/usr/bin/env python3
"""Attribute restored mixed-atom response to exact 8x8 regions on a frozen panel."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
from pilot_restore_mixed_exterior_atoms import masks

PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
POOL = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
OUT = PANEL / 'mixed_atom_part_attribution'
SPEC = ROOT / 'v2/mixed_atom_part_attribution_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def profile(ip, ix, data, row, restored):
    """Return per-restored-atom mass and 8-row distribution for one photo."""
    accum = {}
    for cell in range(64):
        j = row * 64 + cell
        ids = ix[ip[j]:ip[j + 1]]
        val = data[ip[j]:ip[j + 1]].astype(np.float64)
        assert np.isfinite(val).all() and (val >= 0).all()
        for atom, mass in zip(ids[restored[ids]], val[restored[ids]]):
            if mass > 0:
                key = int(atom)
                if key not in accum:
                    accum[key] = np.zeros(8, np.float64)
                accum[key][cell // 8] += float(mass)
    return accum


def battery():
    keep = np.array([False, True, False, True])
    ip = np.array([0, 2, 3] + [3] * 62, np.int64)
    ix = np.array([1, 3, 1], np.int32)
    val = np.array([2., 1., 4.], np.float32)
    p = profile(ip, ix, val, 0, keep)
    assert np.array_equal(p[1], [6., 0, 0, 0, 0, 0, 0, 0])
    assert np.array_equal(p[3], [1., 0, 0, 0, 0, 0, 0, 0])
    OUT.mkdir(exist_ok=True)
    (OUT / 'battery.json').write_text(json.dumps(dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}), indent=2) + '\n')
    print('mixed part attribution battery PASS 3')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    assert json.loads((PANEL / 'complete.json').read_text())['photos'] == 192
    assert json.loads((PANEL / 'mixed_atom_restoration/complete.json').read_text())['rows'] == 192
    selected = pd.read_parquet(PANEL / 'selected.parquet')
    pilot = pd.read_parquet(PANEL / 'mixed_atom_restoration/rows.parquet')
    assert len(selected) == len(pilot) == 192
    assert selected.global_index.is_unique and pilot.global_index.is_unique
    selected = selected.merge(pilot[['global_index', 'restored_mass_share']],
                              on='global_index', validate='one_to_one')
    _, _, restored = masks()
    assert int(restored.sum()) == 458
    records = []
    oracle_error = 0.
    source_files = []
    for file, group in selected.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        cp = CODES / f'{stem}.codes.npz'
        gp = CODES / f'{stem}.global_index.npy'
        pp = POOL / f'{stem}.means.npz'
        gi = np.load(gp)
        with np.load(cp, allow_pickle=False) as z:
            ip, ix, data = z['indptr'], z['indices'], z['data']
        with np.load(pp, allow_pickle=False) as z:
            pg, pip, pix, pv = z['global_index'], z['indptr'], z['indices'], z['data']
        assert np.array_equal(gi, pg) and len(ip) == len(gi) * 64 + 1
        for row in group.itertuples():
            found = np.flatnonzero(gi == int(row.global_index))
            assert len(found) == 1
            k = int(found[0])
            accum = profile(ip, ix, data, k, restored)
            assert accum
            restored_mass = sum(v.sum() for v in accum.values()) / 64
            sl = slice(pip[k], pip[k + 1])
            total_mass = float(np.asarray(pv[sl], np.float64).sum())
            pooled_restored = float(np.asarray(pv[sl], np.float64)[restored[pix[sl]]].sum())
            err = abs(restored_mass - pooled_restored)
            oracle_error = max(oracle_error, err)
            assert err < .025, (row.global_index, err)
            share = restored_mass / total_mass
            assert abs(share - float(row.restored_mass_share)) < .002, row.global_index
            for atom, by_y in accum.items():
                mass = float(by_y.sum())
                records.append(dict(global_index=int(row.global_index),
                    image_uid=row.image_uid, source=row.source, stratum=row.stratum,
                    atom=atom, mass=mass / 64,
                    share_of_photo_restored_mass=mass / (restored_mass * 64),
                    bottom_row_share=float(by_y[-1] / mass),
                    bottom_two_rows_share=float(by_y[-2:].sum() / mass),
                    active_rows=int(np.count_nonzero(by_y))))
        source_files.append(dict(stem=stem, rows=len(group),
            code_sha256=sha(cp), global_index_sha256=sha(gp), pooled_sha256=sha(pp)))
    d = pd.DataFrame(records).sort_values(['global_index', 'mass'], ascending=[True, False])
    assert d.global_index.nunique() == 192
    a = d.groupby('atom').agg(panel_photos=('global_index', 'nunique'),
        panel_sources=('source', 'nunique'), total_response=('mass', 'sum'),
        median_bottom_row_share=('bottom_row_share', 'median')).reset_index()
    a = a.sort_values('total_response', ascending=False)
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT / 'photo_atoms.parquet', index=False)
    a.to_parquet(OUT / 'atoms.parquet', index=False)
    top = d.sort_values('mass', ascending=False).head(50)
    top.to_csv(OUT / 'top_photo_atom_contributions.csv', index=False)
    report = dict(complete=True, photos=192, positive_photo_atom_pairs=len(d),
        positive_atoms=len(a), max_pooled_mass_error=oracle_error,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), PANEL / 'selected.parquet',
            PANEL / 'mixed_atom_restoration/rows.parquet')}, sources=source_files,
        products={p: sha(OUT / p) for p in ('photo_atoms.parquet', 'atoms.parquet',
            'top_photo_atom_contributions.csv')},
        scope='Selected exact-photo localization diagnostic; no semantic mask or prevalence')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('inputs', 'sources', 'products')}, indent=2))


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()

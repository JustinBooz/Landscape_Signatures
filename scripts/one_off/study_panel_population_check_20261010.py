#!/usr/bin/env python3
"""Check of the population figure on the study-panel review page (Claude, 2026-10-10; user: urban sites shown with 0 residents
per hectare). Read-only.

For the panel's single sites and alternatives (proposal.json) and a seeded national sample of release captures:
  1. join: the 1,024 m metadata row the national table took for each capture_id (EXTERNAL_3 metadata_r1024) against the
     release coordinate of that capture_id (capture_locations.parquet): distance between the two coordinates;
  2. value: the stored population_BBTOT_reported_density_per_ha_cell_centre_estimate against an independent recount from
     STATPOP 2024 (BBTOT of every hectare whose centre E_KOORD+50, N_KOORD+50 lies within 1,024 m of the release coordinate,
     divided by the circle's 329.4 ha), and against the same recount at the metadata's own coordinate.
Writes <selection>/population_check.json and prints a summary.
"""
import glob, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
META = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/metadata_r1024')
SEL = Path('/media/jubooz/DISK_4/study_panel_20261010/selection')
STATPOP = Path('/media/jubooz/DISK_2/proxy_data/statpop_hectare/statpop_geodaten_latest.zip')
R = 1024.0; AREA_HA = np.pi * R * R / 1e4
COL = 'population_BBTOT_reported_density_per_ha_cell_centre_estimate'


def main():
    with zipfile.ZipFile(STATPOP) as z, z.open('STATPOP2024.csv') as f:
        sp = pd.read_csv(f, sep=';', usecols=['E_KOORD', 'N_KOORD', 'BBTOT'])
    tree = cKDTree(np.c_[sp.E_KOORD + 50.0, sp.N_KOORD + 50.0]); bb = sp.BBTOT.to_numpy(np.float64)

    def recount(xy):
        return np.array([bb[i].sum() for i in tree.query_ball_point(xy, R)]) / AREA_HA

    prop = json.loads((SEL / 'proposal.json').read_text())
    panel = sorted({int(s['capture_id']) for s in prop['singles']} | {int(a['capture_id']) for k, v in prop['alternatives'].items() if k.startswith('single') for a in v})
    loc = pd.read_parquet(REL / 'release/places/capture_locations.parquet', columns=['capture_id', 'capture_e', 'capture_n'])
    rng = np.random.default_rng(0); sample = rng.choice(loc.capture_id.to_numpy(), 20000, replace=False)
    want = set(panel) | set(int(x) for x in sample)
    parts = []
    for p in sorted(glob.glob(str(META / 'part-*.parquet'))):
        t = pd.read_parquet(p, columns=['capture_id', 'capture_e', 'capture_n', COL]); parts.append(t[t.capture_id.isin(want)])
    md = pd.concat(parts).drop_duplicates('capture_id').set_index('capture_id')
    lc = loc.set_index('capture_id')
    out = {}
    for name, ids in (('panel', panel), ('national_sample', sorted(int(x) for x in sample))):
        ids = [i for i in ids if i in md.index]
        rel_xy = lc.loc[ids, ['capture_e', 'capture_n']].to_numpy(); meta_xy = md.loc[ids, ['capture_e', 'capture_n']].to_numpy()
        d = np.hypot(*(rel_xy - meta_xy).T); stored = md.loc[ids, COL].to_numpy()
        at_rel = recount(rel_xy); at_meta = recount(meta_xy)
        ok = np.isfinite(stored)
        out[name] = dict(n=len(ids), join_distance_m=dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)), max=float(d.max()),
                                                        share_over_100m=float((d > 100).mean())),
                         stored_zero_share=float((stored[ok] == 0).mean()), recount_zero_share_at_release_xy=float((at_rel == 0).mean()),
                         stored_vs_recount_at_meta_xy_max_abs=float(np.nanmax(np.abs(stored[ok] - at_meta[ok]))),
                         stored_vs_recount_at_release_xy_median_abs=float(np.nanmedian(np.abs(stored[ok] - at_rel[ok]))),
                         rows=[dict(capture_id=int(i), join_m=float(dd), stored=float(s), recount_release_xy=float(a), recount_meta_xy=float(b))
                               for i, dd, s, a, b in zip(ids, d, stored, at_rel, at_meta)] if name == 'panel' else None)
        print(name, json.dumps({k: v for k, v in out[name].items() if k != 'rows'}), flush=True)
    for r in out['panel']['rows'][:60]:
        print(r)
    (SEL / 'population_check.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

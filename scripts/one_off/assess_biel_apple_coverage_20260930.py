#!/usr/bin/env python3
"""Read-only, bounded metadata thinning diagnostic; never changes the harvest worklist.

The guarantee is camera-position coverage in LV95, not preservation of visible scenes.
No imagery, model extraction or training is performed. SciPy tree queries are sparse.
"""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'v2_data/biel_acquisition_20260930/lookaround.parquet'
OUTPUT = ROOT / 'v2/biel_apple_coverage_diagnostic_20260930.json'


def select_cover(xy, priority, radius, strata=None):
    """Greedy covering: select newest uncovered point, cover neighbors in its stratum."""
    tree = cKDTree(xy)
    covered = np.zeros(len(xy), bool)
    selected = []
    for i in priority:
        if covered[i]:
            continue
        selected.append(int(i))
        nb = np.asarray(tree.query_ball_point(xy[i], radius), dtype=int)
        if strata is not None:
            nb = nb[strata[nb] == strata[i]]
        covered[nb] = True
    assert covered.all()
    return np.asarray(selected, dtype=int)


def main():
    start = time.monotonic()
    d = pd.read_parquet(INPUT, columns=['source_id', 'captured_at', 'lv95_e', 'lv95_n',
                                       'compass', 'sequence_id', 'collection_id'])
    assert not d.source_id.duplicated().any()
    dates = pd.to_datetime(d.captured_at, utc=True, format='ISO8601', errors='raise')
    xy = d[['lv95_e', 'lv95_n']].to_numpy(float)
    assert np.isfinite(xy).all()
    years = dates.dt.year.to_numpy()
    # Apple heading is in radians in this ledger; do not apply this to other sources.
    hbin = np.floor(np.mod(d.compass.to_numpy(float), 2*np.pi) / (np.pi/2)).astype(int)
    priority = np.lexsort((d.source_id.to_numpy(str), -dates.astype('int64').to_numpy()))
    origin = np.array([2483000., 1072000.])
    grid_keys = {}
    for cell in (10, 25, 50, 100):
        g = np.floor((xy-origin)/cell).astype(np.int64)
        grid_keys[cell] = g[:, 0] * 10000000 + g[:, 1]
    base_cells = {cell: len(np.unique(key)) for cell, key in grid_keys.items()}

    def repair_50m(sel):
        key = grid_keys[50]
        occupied = set(key[sel].tolist())
        extra = []
        for i in priority:
            if key[i] not in occupied:
                extra.append(int(i))
                occupied.add(key[i])
        return np.r_[sel, extra].astype(int), len(extra)

    def metrics(sel):
        distances = cKDTree(xy[sel]).query(xy, k=1, workers=1)[0]
        return dict(panoramas=int(len(sel)), retained_fraction=float(len(sel)/len(d)),
                    projected_four_crops=int(len(sel)*4),
                    projected_aligned_int8_gb=float(len(sel)*4*1117314/1e9),
                    nearest_camera_metres=dict(zip(['median', 'p95', 'p99', 'max'],
                                                   np.quantile(distances, [.5, .95, .99, 1.]).tolist())),
                    occupied_cell_retention={str(s):float(len(np.unique(k[sel]))/base_cells[s])
                                             for s,k in grid_keys.items()},
                    retained_by_year={str(y):int(np.sum(years[sel]==y)) for y in np.unique(years)})

    curves = []
    for radius in (5., 10., 20.):
        for name, strata in [('latest_coverage_core', None),
                             ('each_year_and_heading_quadrant', years*4+hbin)]:
            sel = select_cover(xy, priority, radius, strata)
            sel, extra = repair_50m(sel)
            m = metrics(sel)
            if strata is not None:
                worst = 0.
                for group in np.unique(strata):
                    ix = np.flatnonzero(strata == group)
                    si = sel[strata[sel] == group]
                    worst = max(worst, float(cKDTree(xy[si]).query(xy[ix], workers=1)[0].max()))
                m['max_same_year_heading_camera_distance_m'] = worst
            else:
                assert m['nearest_camera_metres']['max'] <= radius + 1e-7
            assert m['occupied_cell_retention']['50'] == 1.
            rec = dict(policy=name, radius_m=radius, repair_50m_added=extra, **m)
            curves.append(rec)
            print(json.dumps(rec), flush=True)

    # Explicitly measure the gaps from globally deleting earlier captures.
    alternatives = []
    for name, keep in [('only_2025', years == 2025), ('only_2025_or_2026', years >= 2025)]:
        alternatives.append(dict(policy=name, **metrics(np.flatnonzero(keep))))
    output = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                  input=str(INPUT.relative_to(ROOT)), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  original_panoramas=len(d), unique_source_ids=int(d.source_id.nunique()),
                  by_year={str(y):int(np.sum(years==y)) for y in np.unique(years)},
                  sequence_ids_present=int(d.sequence_id.notna().sum()),
                  collection_ids_present=int(d.collection_id.notna().sum()),
                  heading_unit='Apple ledger radians; four quadrants are an engineering sensitivity, not object visibility',
                  occupied_cells={str(k):v for k,v in base_cells.items()},
                  grid_origin_lv95=origin.tolist(), policy_curves=curves,
                  naive_year_filter_diagnostics=alternatives,
                  elapsed_seconds=time.monotonic()-start,
                  limitations=['Metadata inventory, not downloaded/eligible imagery.',
                               '2D camera proximity does not establish visual or route equivalence.',
                               'No route, junction, elevation, image-quality or visual-novelty guards applied.',
                               'All 50m occupied cells retained only on the stated anchored grid.',
                               'Panorama-to-four-crop and aligned-int8 storage are projections.',
                               'No selected worklist was applied or harvest job changed.'])
    OUTPUT.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps({'year_filter_diagnostics':alternatives,'elapsed_seconds':output['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()

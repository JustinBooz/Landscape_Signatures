#!/usr/bin/env python
"""Read-only, streaming identity/missingness audit for landscape physical anchors."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / 'graph_pipeline/outputs_v2_7b'
OUT = BASE / 'global_atom_landscape_20260923/anchors/design_audit/geodata_identity_audit.json'
FIELDS = ['elevation_m', 'slope_deg', 'aspect_deg', 'nearest_forest_distance_m',
          'nearest_water_distance_m', 'nearest_building_distance_m',
          'building_density_100m', 'building_density_250m', 'road_density_100m',
          'road_density_250m', 'nearest_building_height_proxy_m', 'nearest_building_year']


def identity(path):
    st = path.stat()
    return dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def main():
    start = time.time()
    manifest = BASE / 'manifest.parquet'
    geography = BASE / 'geodata_enriched.parquet'
    mf, gf = pq.ParquetFile(manifest), pq.ParquetFile(geography)
    assert mf.metadata.num_rows == gf.metadata.num_rows
    batch = 250_000
    mit = mf.iter_batches(batch_size=batch, columns=['global_index', 'image_uid'])
    git = gf.iter_batches(batch_size=batch, columns=['global_index', 'image_uid', *FIELDS])
    count = 0
    missing = {f: 0 for f in FIELDS}
    zeros = {f: 0 for f in FIELDS}
    minima = {f: float('inf') for f in FIELDS}
    maxima = {f: -float('inf') for f in FIELDS}
    uid_nulls = 0
    for m in mit:
        g = next(git)
        assert len(m) == len(g), 'Batch alignment differs: use explicit UID join'
        mi, gi = m.column(0).to_numpy(), g.column(0).to_numpy()
        assert np.array_equal(mi, np.arange(count, count+len(m))), 'Noncanonical manifest global_index'
        assert np.array_equal(mi, gi), 'Geodata global_index is not aligned'
        assert m.column(1).equals(g.column(1)), 'Geodata UID mismatch'
        uid_nulls += g.column(1).null_count
        for f in FIELDS:
            v = g.column(g.schema.get_field_index(f)).to_numpy(zero_copy_only=False)
            finite = np.isfinite(v)
            missing[f] += int((~finite).sum())
            zeros[f] += int((finite & (v == 0)).sum())
            if finite.any():
                minima[f] = min(minima[f], float(v[finite].min()))
                maxima[f] = max(maxima[f], float(v[finite].max()))
        count += len(m)
    assert next(git, None) is None and count == mf.metadata.num_rows
    assert uid_nulls == 0
    result = dict(scope='Complete corpus exact positional global_index and UID comparison; physical context only.',
                  status='PASS', rows=count, uid_nulls=uid_nulls,
                  inputs=[identity(manifest), identity(geography)],
                  script={**identity(Path(__file__)), 'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                  fields={f:dict(nonfinite=missing[f], nonfinite_fraction=missing[f]/count,
                                 zero=zeros[f], min=minima[f] if minima[f] != float('inf') else None,
                                 max=maxima[f] if maxima[f] != -float('inf') else None) for f in FIELDS},
                  caveats=['Zero distance is not missing and geographic proximity is not visible pixel content.',
                           'A full UID match establishes alignment, not geodata semantic accuracy.',
                           'Missing terrain/building attributes must remain missing, not negative landscape evidence.'],
                  seconds=time.time()-start)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temp.replace(OUT)
    print(json.dumps({'output':str(OUT), 'rows':count, 'status':'PASS', 'seconds':result['seconds'],
                      'nonfinite_fraction':{f:missing[f]/count for f in FIELDS}}), flush=True)


if __name__ == '__main__':
    main()

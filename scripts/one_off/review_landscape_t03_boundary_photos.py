#!/usr/bin/env python3
"""Run a larger, nonoverlapping boundary stress review for tunnel mass <0.03."""
from pathlib import Path

import pandas as pd
import review_landscape_t03_boundary_selector as probe

root = Path(__file__).resolve().parents[2]
base = root / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924'
probe.OUT = base / 'landscape_t03_boundary_photo_probe'
probe.OUT.mkdir(parents=True, exist_ok=True)
probe.SPEC = root / 'v2/landscape_t03_boundary_photo_probe_20260924.md'
probe.BANDS = (('boundary_upper', 0.025, 0.03, 10),
               ('boundary_lower', 0.02, 0.025, 10))
prior = pd.concat([
    pd.read_parquet(base / 'tunnel_full_corpus_photo_probe/selection.parquet', columns=['image_uid']),
    pd.read_parquet(base / 'landscape_low_mass_photo_probe/selection.parquet', columns=['image_uid'])
], ignore_index=True).drop_duplicates()
probe.PRIOR = probe.OUT / 'prior_uids.parquet'
if probe.PRIOR.exists():
    assert pd.read_parquet(probe.PRIOR).equals(prior)
else:
    prior.to_parquet(probe.PRIOR, index=False)

if __name__ == '__main__':
    probe.main()

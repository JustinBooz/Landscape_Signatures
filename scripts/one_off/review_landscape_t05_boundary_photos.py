#!/usr/bin/env python3
"""Caption-free 160-photo check immediately below a candidate 0.05 cutoff."""
from pathlib import Path

import review_landscape_t03_boundary_selector as probe

root = Path(__file__).resolve().parents[2]
probe.OUT = root / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/landscape_t05_boundary_photo_probe'
probe.SPEC = root / 'v2/landscape_t05_boundary_photo_probe_20260924.md'
probe.BANDS = (('boundary_upper', 0.04, 0.05, 10),
               ('boundary_lower', 0.03, 0.04, 10))

if __name__ == '__main__':
    probe.main()
